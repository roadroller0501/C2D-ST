# Copyright 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
#
# Computes neighborhood attention with the semantics of NATTEN 0.17
# (https://github.com/SHI-Labs/NATTEN): its neighborhood definition and relative
# positional bias indexing, as c2dst/nn/natten_triton.py does.  NATTEN is under the
# MIT License:
#
# MIT License
#
# Copyright (c) 2022 - 2024 Ali Hassani.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Fused neighborhood attention for the C2D-ST attention modules (Triton, CUDA only).

``na2d_fused(q, k, v, rpb, rpe, kernel_size)`` and ``na1d_fused(...)`` compute, for
every query position of an unpadded (B, heads, H, W, D) / (B, heads, L, D) grid,

    s_j = <q, k_j> + rpb[h, dh + Kh - 1, dw + Kw - 1]          (dh, dw = key - query)
    out = sum_j softmax(s)_j * (v_j + rpe[h, slot_j, :])

over the Kh x Kw (or K) window centred on the query, skipping window slots that
fall outside the grid.  This is the same function as the padded path in
``c2dst.nn.attention`` (zero-pad by K//2, NATTEN ``na*_qk``, mask the padding,
softmax, ``na*_av`` plus the ``rpe`` einsum, crop): for every kept query of the
padded grid the NATTEN window start is not clamped, so its window is the centred
window, and masked slots get probability 0.  ``q`` must already be scaled.

The attention weights are never written to memory.  The forward kernel keeps an
online softmax in fp32 per query and stores the output and the per-query
logsumexp.  The backward recomputes the weights p from q, k, rpb and the
logsumexp.  A query-centric kernel gives dq, Delta = sum_j p_j <dO, v_j + rpe_j> and
per-program partial sums for drpe (fp32 atomics into a buffer that only that program
touches, then a torch sum, so the result is deterministic).  Delta = <dO, out> + r:
the stored output is rounded to the input dtype, and r = sum_j p_j (<dO, v_j + rpe_j> -
<dO, out>), summed over the window in fp32, is what that rounding took away.  The logit
gradients p_j (<dO, v_j + rpe_j> - Delta) of a query then sum to 0 up to fp32 rounding
in fp16 and bf16 too.  A key-centric kernel (the queries that see key j are the centred
window around j, so no atomics) reads Delta and gives dk, dv and, per program and window
slot, partial sums for drpb, which a torch sum adds up.  Inputs can be fp32, fp16 or
bf16; all arithmetic is fp32; outputs and dq/dk/dv have the input dtype, drpb/drpe the
dtype of rpb/rpe.  Head dim up to 128, any grid size.
"""
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

from c2dst.nn.natten_triton import _MAX_D  # noqa: E402  (head dim limit of both kernel sets)


def available(*ts) -> bool:
    """True when the fused op can run on these tensors (at least one): Triton, CUDA with
    compute capability >= 7.5, C2DST_NA_TRITON not 0 (natten_triton.triton_enabled),
    D <= 128."""
    from c2dst.nn.natten_triton import triton_enabled

    return (_HAS_TRITON and len(ts) > 0 and all(triton_enabled(t) for t in ts)
            and all(t.shape[-1] <= _MAX_D for t in ts))


if _HAS_TRITON:

    @triton.jit
    def _tile_pos(pid, H, W, n_tw, TH: tl.constexpr, TW: tl.constexpr):
        tile_h = pid // n_tw
        tile_w = pid % n_tw
        i = tl.arange(0, TH * TW)
        ph = tile_h * TH + i // TW
        pw = tile_w * TW + i % TW
        return ph, pw, (ph < H) & (pw < W)

    @triton.jit
    def _fwd_kernel(
        q_ptr, k_ptr, v_ptr, rpb_ptr, rpe_ptr, o_ptr, lse_ptr,
        H, W, D, n_heads, n_tw,
        Kh: tl.constexpr, Kw: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        RW: tl.constexpr = 2 * Kw - 1
        Ph: tl.constexpr = Kh // 2
        Pw: tl.constexpr = Kw // 2
        bh = tl.program_id(1).to(tl.int64)
        ph, pw, pmask = _tile_pos(tl.program_id(0), H, W, n_tw, TH, TW)
        N = H * W
        offs_q = (ph * W + pw).to(tl.int64)
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        base = bh * N * D
        q = tl.load(q_ptr + base + offs_q[:, None] * D + offs_d[None, :],
                    mask=pmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        head = bh % n_heads
        rpb_base = rpb_ptr + head * ((2 * Kh - 1) * RW)
        rpe_base = rpe_ptr + head * (Kh * Kw * D)
        m_i = tl.full((TH * TW,), -1.0e30, tl.float32)
        l_i = tl.zeros((TH * TW,), tl.float32)
        acc = tl.zeros((TH * TW, BD), tl.float32)
        for th in range(Kh):
            kh = ph + (th - Ph)
            okh = pmask & (kh >= 0) & (kh < H)
            for tw in range(Kw):
                kw = pw + (tw - Pw)
                ok = okh & (kw >= 0) & (kw < W)
                key = (kh * W + kw).to(tl.int64)
                lm = ok[:, None] & dmask[None, :]
                kk = tl.load(k_ptr + base + key[:, None] * D + offs_d[None, :],
                             mask=lm, other=0.0).to(tl.float32)
                b = tl.load(rpb_base + (th + Kh - 1 - Ph) * RW + (tw + Kw - 1 - Pw)).to(tl.float32)
                s = (tl.sum(q * kk, axis=1) + b) * LOG2E
                s = tl.where(ok, s, float("-inf"))
                m_new = tl.maximum(m_i, s)
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(s - m_new)
                l_i = l_i * alpha + p
                vv = tl.load(v_ptr + base + key[:, None] * D + offs_d[None, :],
                             mask=lm, other=0.0).to(tl.float32)
                rp = tl.load(rpe_base + (th * Kw + tw) * D + offs_d,
                             mask=dmask, other=0.0).to(tl.float32)
                acc = acc * alpha[:, None] + p[:, None] * (vv + rp[None, :])
                m_i = m_new
        l_i = tl.where(l_i > 0, l_i, 1.0)
        out = acc / l_i[:, None]
        tl.store(o_ptr + base + offs_q[:, None] * D + offs_d[None, :],
                 out.to(o_ptr.dtype.element_ty), mask=pmask[:, None] & dmask[None, :])
        tl.store(lse_ptr + bh * N + offs_q, m_i + tl.log2(l_i), mask=pmask)

    @triton.jit
    def _bwd_q_kernel(
        q_ptr, k_ptr, v_ptr, o_ptr, do_ptr, lse_ptr, rpb_ptr, rpe_ptr,
        dq_ptr, delta_ptr, prpe_ptr,
        H, W, D, n_heads, n_tw, n_tiles, G,
        Kh: tl.constexpr, Kw: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        """dq, Delta and per-program partial sums of drpe.

        With e_j = <dO, v_j + rpe_j> and ref = <dO, out> (the stored, rounded output):
        r = sum p_j (e_j - ref), Delta = ref + r = sum p_j e_j,
        dq = sum p_j (e_j - ref - r) k_j, in one pass over the window (r is known only at
        the end, so sum p_j k_j is kept too).  ref differs from Delta only by the rounding
        of the output, so r is small and a slot of negligible weight adds nothing to ref.

        Program (g, bh) handles tiles g, g + G, ...; its partial rows prpe[bh, g, :, :] are
        touched by no other program."""
        LOG2E: tl.constexpr = 1.4426950408889634
        RW: tl.constexpr = 2 * Kw - 1
        KK: tl.constexpr = Kh * Kw
        Ph: tl.constexpr = Kh // 2
        Pw: tl.constexpr = Kw // 2
        g = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        N = H * W
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        base = bh * N * D
        head = bh % n_heads
        rpb_base = rpb_ptr + head * ((2 * Kh - 1) * RW)
        rpe_base = rpe_ptr + head * (KK * D)
        prpe_base = prpe_ptr + (bh * G + g) * (KK * D)
        for tile in range(g, n_tiles, G):
            ph, pw, pmask = _tile_pos(tile, H, W, n_tw, TH, TW)
            offs_q = (ph * W + pw).to(tl.int64)
            m2 = pmask[:, None] & dmask[None, :]
            qoff = base + offs_q[:, None] * D + offs_d[None, :]
            q = tl.load(q_ptr + qoff, mask=m2, other=0.0).to(tl.float32)
            do = tl.load(do_ptr + qoff, mask=m2, other=0.0).to(tl.float32)
            o = tl.load(o_ptr + qoff, mask=m2, other=0.0).to(tl.float32)
            ref = tl.sum(do * o, axis=1)
            lse = tl.load(lse_ptr + bh * N + offs_q, mask=pmask, other=0.0)
            r = tl.zeros((TH * TW,), tl.float32)
            pk = tl.zeros((TH * TW, BD), tl.float32)
            dq = tl.zeros((TH * TW, BD), tl.float32)
            for th in range(Kh):
                kh = ph + (th - Ph)
                okh = pmask & (kh >= 0) & (kh < H)
                for tw in range(Kw):
                    kw = pw + (tw - Pw)
                    ok = okh & (kw >= 0) & (kw < W)
                    key = (kh * W + kw).to(tl.int64)
                    lm = ok[:, None] & dmask[None, :]
                    kk = tl.load(k_ptr + base + key[:, None] * D + offs_d[None, :],
                                 mask=lm, other=0.0).to(tl.float32)
                    b = tl.load(rpb_base + (th + Kh - 1 - Ph) * RW + (tw + Kw - 1 - Pw)).to(tl.float32)
                    s = (tl.sum(q * kk, axis=1) + b) * LOG2E
                    p = tl.where(ok, tl.exp2(s - lse), 0.0)
                    vv = tl.load(v_ptr + base + key[:, None] * D + offs_d[None, :],
                                 mask=lm, other=0.0).to(tl.float32)
                    rp = tl.load(rpe_base + (th * Kw + tw) * D + offs_d,
                                 mask=dmask, other=0.0).to(tl.float32)
                    pe = p * (tl.sum(do * (vv + rp[None, :]), axis=1) - ref)
                    r += pe
                    dq += pe[:, None] * kk
                    pk += p[:, None] * kk
                    tl.atomic_add(prpe_base + (th * Kw + tw) * D + offs_d,
                                  tl.sum(p[:, None] * do, axis=0), mask=dmask)
            tl.store(delta_ptr + bh * N + offs_q, ref + r, mask=pmask)
            dq -= r[:, None] * pk
            tl.store(dq_ptr + qoff, dq.to(dq_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _bwd_kv_kernel(
        q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, rpb_ptr, rpe_ptr,
        dk_ptr, dv_ptr, prpb_ptr,
        H, W, D, n_heads, n_tw, n_tiles,
        Kh: tl.constexpr, Kw: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        """Key-centric dk, dv: key j is in slot t of query j + P - t.  Every valid (query,
        slot) pair is met at exactly one key, so the logit gradients ds summed per slot are
        drpb: program (tile, bh) writes its sums to its own row prpb[bh, tile, :]."""
        LOG2E: tl.constexpr = 1.4426950408889634
        RW: tl.constexpr = 2 * Kw - 1
        Ph: tl.constexpr = Kh // 2
        Pw: tl.constexpr = Kw // 2
        bh = tl.program_id(1).to(tl.int64)
        jh, jw, jmask = _tile_pos(tl.program_id(0), H, W, n_tw, TH, TW)
        N = H * W
        offs_j = (jh * W + jw).to(tl.int64)
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        base = bh * N * D
        m2 = jmask[:, None] & dmask[None, :]
        joff = base + offs_j[:, None] * D + offs_d[None, :]
        kk = tl.load(k_ptr + joff, mask=m2, other=0.0).to(tl.float32)
        vv = tl.load(v_ptr + joff, mask=m2, other=0.0).to(tl.float32)
        head = bh % n_heads
        rpb_base = rpb_ptr + head * ((2 * Kh - 1) * RW)
        rpe_base = rpe_ptr + head * (Kh * Kw * D)
        prpb_base = prpb_ptr + (bh * n_tiles + tl.program_id(0)) * (Kh * Kw)
        dk = tl.zeros((TH * TW, BD), tl.float32)
        dv = tl.zeros((TH * TW, BD), tl.float32)
        for th in range(Kh):
            qh = jh + (Ph - th)
            okh = jmask & (qh >= 0) & (qh < H)
            for tw in range(Kw):
                qw = jw + (Pw - tw)
                ok = okh & (qw >= 0) & (qw < W)
                qi = (qh * W + qw).to(tl.int64)
                lm = ok[:, None] & dmask[None, :]
                qoff = base + qi[:, None] * D + offs_d[None, :]
                q = tl.load(q_ptr + qoff, mask=lm, other=0.0).to(tl.float32)
                do = tl.load(do_ptr + qoff, mask=lm, other=0.0).to(tl.float32)
                lse = tl.load(lse_ptr + bh * N + qi, mask=ok, other=0.0)
                delta = tl.load(delta_ptr + bh * N + qi, mask=ok, other=0.0)
                b = tl.load(rpb_base + (th + Kh - 1 - Ph) * RW + (tw + Kw - 1 - Pw)).to(tl.float32)
                s = (tl.sum(q * kk, axis=1) + b) * LOG2E
                p = tl.where(ok, tl.exp2(s - lse), 0.0)
                rp = tl.load(rpe_base + (th * Kw + tw) * D + offs_d,
                             mask=dmask, other=0.0).to(tl.float32)
                dp = tl.sum(do * (vv + rp[None, :]), axis=1)
                ds = p * (dp - delta)
                dv += p[:, None] * do
                dk += ds[:, None] * q
                tl.store(prpb_base + (th * Kw + tw), tl.sum(ds, axis=0))
        tl.store(dk_ptr + joff, dk.to(dk_ptr.dtype.element_ty), mask=m2)
        tl.store(dv_ptr + joff, dv.to(dv_ptr.dtype.element_ty), mask=m2)


# (BQ, TW, num_warps); TW is used for 2D only.  Env NA_FUSED_BQ / _TW / _NW override
# (powers of two).
_DEFAULTS_2D = {"fwd": (32, 8, 4), "bq": (32, 8, 4), "bkv": (16, 8, 2)}
_DEFAULTS_1D = {"fwd": (32, 32, 2), "bq": (32, 32, 2), "bkv": (32, 32, 2)}
_SM_COUNT = {}


def _cfg(H, W, D, kind):
    from c2dst.nn.natten_triton import env_pow2

    BD = max(16, triton.next_power_of_2(D))
    bq, tw, nw = (_DEFAULTS_1D if H == 1 else _DEFAULTS_2D)[kind]
    BQ = env_pow2("NA_FUSED_BQ", bq)
    if BD >= 128:
        BQ = min(BQ, 32)
    nw = env_pow2("NA_FUSED_NW", nw)
    if H == 1:
        return 1, BQ, BD, nw
    TW = min(env_pow2("NA_FUSED_TW", tw), BQ, triton.next_power_of_2(W))
    return BQ // TW, TW, BD, nw


def _sm_count(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


class _NAFused(torch.autograd.Function):
    """q, k, v: (BH, H, W, D) contiguous; rpb: (heads, 2Kh-1, 2Kw-1); rpe: (heads, Kh*Kw, D)."""

    @staticmethod
    def forward(ctx, q, k, v, rpb, rpe, n_heads, Kh, Kw):
        BH, H, W, D = q.shape
        out = torch.empty_like(q)
        lse = torch.empty(BH, H * W, device=q.device, dtype=torch.float32)
        TH, TW, BD, nw = _cfg(H, W, D, "fwd")
        n_tw = triton.cdiv(W, TW)
        grid = (triton.cdiv(H, TH) * n_tw, BH)
        with torch.cuda.device(q.device):  # Triton launches on the current device
            _fwd_kernel[grid](q, k, v, rpb, rpe, out, lse, H, W, D, n_heads, n_tw,
                              Kh=Kh, Kw=Kw, TH=TH, TW=TW, BD=BD, num_warps=nw)
        ctx.save_for_backward(q, k, v, out, lse, rpb, rpe)
        ctx.geom = (n_heads, Kh, Kw)
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse, rpb, rpe = ctx.saved_tensors
        n_heads, Kh, Kw = ctx.geom
        BH, H, W, D = q.shape
        KK = Kh * Kw
        do = do.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty(BH, H * W, device=q.device, dtype=torch.float32)

        TH, TW, BD, nw = _cfg(H, W, D, "bq")
        n_tw = triton.cdiv(W, TW)
        n_tiles = triton.cdiv(H, TH) * n_tw
        G = max(1, min(n_tiles, triton.cdiv(8 * _sm_count(q.device), BH)))
        prpe = torch.zeros(BH, G, KK, D, device=q.device, dtype=torch.float32)
        with torch.cuda.device(q.device):
            _bwd_q_kernel[(G, BH)](q, k, v, out, do, lse, rpb, rpe, dq, delta, prpe,
                                   H, W, D, n_heads, n_tw, n_tiles, G,
                                   Kh=Kh, Kw=Kw, TH=TH, TW=TW, BD=BD, num_warps=nw)

        TH, TW, BD, nw = _cfg(H, W, D, "bkv")
        n_tw = triton.cdiv(W, TW)
        n_tiles = triton.cdiv(H, TH) * n_tw
        prpb = torch.empty(BH, n_tiles, KK, device=q.device, dtype=torch.float32)
        with torch.cuda.device(q.device):
            _bwd_kv_kernel[(n_tiles, BH)](
                q, k, v, do, lse, delta, rpb, rpe, dk, dv, prpb,
                H, W, D, n_heads, n_tw, n_tiles,
                Kh=Kh, Kw=Kw, TH=TH, TW=TW, BD=BD, num_warps=nw)

        B = BH // n_heads
        drpb_win = prpb.view(B, n_heads, n_tiles, KK).sum((0, 2)).view(n_heads, Kh, Kw)
        drpb = torch.zeros(rpb.shape, device=rpb.device, dtype=torch.float32)
        Ph, Pw = Kh // 2, Kw // 2
        drpb[:, Kh - 1 - Ph:Kh - 1 - Ph + Kh, Kw - 1 - Pw:Kw - 1 - Pw + Kw] = drpb_win
        drpe = prpe.view(B, n_heads, G, KK, D).sum((0, 2))
        return dq, dk, dv, drpb.to(rpb.dtype), drpe.to(rpe.dtype), None, None, None


def _check(q, k, v, rpb, rpe, n_heads, KK):
    if not (q.shape == k.shape == v.shape):
        raise ValueError(f"q/k/v shape mismatch: {q.shape} {k.shape} {v.shape}")
    if q.shape[1] != n_heads:
        raise ValueError(f"heads {q.shape[1]} != rpb heads {n_heads}")
    if tuple(rpe.shape) != (n_heads, KK, q.shape[-1]):
        raise ValueError(f"rpe shape {tuple(rpe.shape)} != {(n_heads, KK, q.shape[-1])}")
    for name, t in (("k", k), ("v", v), ("rpb", rpb), ("rpe", rpe)):
        if t.device != q.device:  # the kernels get raw pointers
            raise ValueError(f"{name} on {t.device}, q on {q.device}")
    if not available(q):
        raise RuntimeError("na_fused needs Triton, CUDA tensors on sm75+, head dim <= 128 "
                           "and C2DST_NA_TRITON not set to 0")


def _ks(kernel_size, n):
    ks = (kernel_size,) * n if isinstance(kernel_size, int) else tuple(kernel_size)
    if len(ks) != n or any(x < 1 or x % 2 != 1 for x in ks):
        raise ValueError(f"kernel_size must be {n} odd numbers, got {kernel_size}")
    return ks


def na2d_fused(q, k, v, rpb, rpe, kernel_size):
    """q, k, v: (B, heads, H, W, D), q pre-scaled; rpb: (heads, 2Kh-1, 2Kw-1);
    rpe: (heads, Kh*Kw, D) -> (B, heads, H, W, D)."""
    Kh, Kw = _ks(kernel_size, 2)
    B, nh, H, W, D = q.shape
    if tuple(rpb.shape) != (nh, 2 * Kh - 1, 2 * Kw - 1):
        raise ValueError(f"rpb shape {tuple(rpb.shape)}")
    _check(q, k, v, rpb, rpe, rpb.shape[0], Kh * Kw)
    dt = q.dtype
    f = lambda t: t.to(dt).reshape(B * nh, H, W, D).contiguous()
    out = _NAFused.apply(f(q), f(k), f(v), rpb.contiguous(), rpe.contiguous(), nh, Kh, Kw)
    return out.view(B, nh, H, W, D)


def na1d_fused(q, k, v, rpb, rpe, kernel_size):
    """q, k, v: (B, heads, L, D), q pre-scaled; rpb: (heads, 2K-1);
    rpe: (heads, K, D) -> (B, heads, L, D)."""
    (K,) = _ks(kernel_size, 1)
    B, nh, L, D = q.shape
    if tuple(rpb.shape) != (nh, 2 * K - 1):
        raise ValueError(f"rpb shape {tuple(rpb.shape)}")
    _check(q, k, v, rpb, rpe, rpb.shape[0], K)
    dt = q.dtype
    f = lambda t: t.to(dt).reshape(B * nh, 1, L, D).contiguous()
    out = _NAFused.apply(f(q), f(k), f(v), rpb.reshape(nh, 1, 2 * K - 1).contiguous(),
                         rpe.contiguous(), nh, 1, K)
    return out.view(B, nh, L, D)


__all__ = ["available", "na1d_fused", "na2d_fused"]
