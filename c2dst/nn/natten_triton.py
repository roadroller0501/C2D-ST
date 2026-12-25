# Copyright 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
#
# Re-implements the semantics of NATTEN 0.17 (https://github.com/SHI-Labs/NATTEN):
# neighborhood definition, dilation, causal masking and relative positional bias
# indexing of its unfused ops.  NATTEN is under the MIT License:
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
"""Triton re-implementation of NATTEN 0.17's *unfused* neighborhood attention ops.

NATTEN >= 0.20 removed the unfused ops that materialize the attention weights
(``na1d_qk``/``na1d_av``/``na2d_qk``/``na2d_av``) and their relative positional
biases (``rpb``).  The C2D-ST attention modules need the materialized attention
(they mask the zero-padded border and add a value-side ``rpe``), so this module
provides drop-in replacements with NATTEN 0.17 semantics:

    attn = na2d_qk(q, k, kernel_size, dilation, is_causal, rpb)
        q, k : (B, heads, H, W, D)            -> attn : (B, heads, H, W, Kh*Kw)
    out  = na2d_av(attn, v, kernel_size, dilation, is_causal)
        attn : (B, heads, H, W, Kh*Kw), v : (B, heads, H, W, D) -> (B, heads, H, W, D)

(1D variants use (B, heads, L, D) / (B, heads, L, K)).

Neighborhood definition (identical to NATTEN 0.17), per spatial axis of length L,
kernel K, dilation d, for query index i (g = i % d, ig = i // d, Lg = #positions
in dilation group g):
    non-causal: start = clamp(ig - K//2, 0, Lg - K), keys = (start + t) * d + g
    causal    : start = max(ig - K + 1, 0), keys as above, keys with
                (start + t) > ig are masked (-inf in qk).
rpb index for a key = (key - query) / d + K - 1 (NATTEN's pb_start rule).

CUDA tensors use Triton kernels (fp32 accumulation, fp32/fp16/bf16 inputs) on GPUs
of compute capability >= 7.5 (Turing; only sm75 GPUs were tested); CPU tensors, older
GPUs, head dim > 128 and C2DST_NA_TRITON=0 use a pure PyTorch gather fallback with the
same semantics.
Both are differentiable w.r.t. q, k, v, attn and rpb.

On CUDA the C2D-ST modules now use the fused kernels of ``c2dst.nn.na_fused``;
these ops are the reference and the CPU path (and run on CUDA when
C2DST_NA_FUSED=0 is set).
"""

import os
from collections import OrderedDict
from functools import lru_cache
from typing import Optional, Sequence, Tuple, Union

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

_MIN_CC = (7, 5)  # Turing (sm75) and newer; the kernels were tested on sm75 GPUs only
_CC_CACHE = {}


def triton_enabled(t: torch.Tensor) -> bool:
    """Triton kernels may run on ``t``: Triton imports, ``t`` is on a CUDA device of
    compute capability >= 7.5, and C2DST_NA_TRITON=0 is not set (that forces the
    PyTorch gather path on CUDA too).  Used by this module and c2dst.nn.na_fused."""
    if not (_HAS_TRITON and t.is_cuda):
        return False
    if os.environ.get("C2DST_NA_TRITON", "1") == "0":
        return False
    idx = t.device.index if t.device.index is not None else torch.cuda.current_device()
    if idx not in _CC_CACHE:
        _CC_CACHE[idx] = tuple(torch.cuda.get_device_capability(idx))
    return _CC_CACHE[idx] >= _MIN_CC


IntOrTuple = Union[int, Sequence[int]]
BoolOrTuple = Union[bool, Sequence[bool]]


# --------------------------------------------------------------------------- #
# Argument helpers (NATTEN 0.17 compatible)
# --------------------------------------------------------------------------- #
def _to_tuple(x, n, typ):
    if isinstance(x, typ):
        return tuple(x for _ in range(n))
    x = tuple(x)
    if len(x) != n:
        raise ValueError(f"Expected {n} values, got {x}")
    return x


def check_all_args(
    na_dim: int,
    kernel_size: IntOrTuple,
    dilation: IntOrTuple,
    is_causal: Optional[BoolOrTuple],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[bool, ...]]:
    """Same contract as ``natten.utils.check_all_args`` in NATTEN 0.17."""
    is_causal = False if is_causal is None else is_causal
    ks = _to_tuple(kernel_size, na_dim, int)
    dil = _to_tuple(dilation, na_dim, int)
    causal = _to_tuple(is_causal, na_dim, bool)
    for k in ks:
        if k < 2 or k % 2 != 1:
            raise ValueError(f"Kernel size must be an odd number > 1, got {ks}.")
    for d in dil:
        if d < 1:
            raise ValueError(f"Dilation must be >= 1, got {dil}.")
    return ks, dil, causal


# --------------------------------------------------------------------------- #
# Neighborhood index tables
# --------------------------------------------------------------------------- #
# one utterance needs six tables: the padded frequency axes (86, 46, 26) and time axis of the 2D
# grids (K = 7), the padded time axis of the 1D stage (K = 31) and its single row (L = K = 1).
# Not many more: this cache is outside the byte bound of _GEOM_CACHE.
@lru_cache(maxsize=8)
def _axis_tables_cpu(L: int, K: int, d: int, causal: bool):
    """Per-axis int32 tables.

    Forward (per query i):  key(i, t) = base[i] + t * d   for t < K
                             valid(i, t) = t < nvalid[i]
                             rpb index    = relbase[i] + t
    Inverse (per key j): the queries attending j are
                             qlo[j] + m * d   for m < cnt[j]
    (contiguous in dilation-group coordinates), with slot t = (j - base[q]) / d.
    keys/valid/rel [L, K] are also returned for the PyTorch fallback.
    """
    if L < K * d:
        raise ValueError(
            f"Input axis length ({L}) must be >= kernel_size * dilation ({K}*{d})."
        )
    i = torch.arange(L)
    g = i % d
    ig = i // d
    Lg = (L - g + d - 1) // d
    t = torch.arange(K)
    if causal:
        start = torch.clamp(ig - K + 1, min=0)
        kg = start[:, None] + t[None, :]
        valid = kg <= ig[:, None]
        kg = torch.minimum(kg, (Lg - 1)[:, None])  # keep in-bounds for loads
    else:
        start = torch.minimum(torch.clamp(ig - K // 2, min=0), Lg - K)
        kg = start[:, None] + t[None, :]
        valid = torch.ones(L, K, dtype=torch.bool)
    keys = kg * d + g[:, None]
    rel = (kg - ig[:, None]) + (K - 1)
    base = start * d + g
    nvalid = valid.sum(1)
    relbase = start - ig + (K - 1)

    # inverse sets, vectorised (the per-element Python loop cost ~10 ms per new
    # sequence length, i.e. most of the time of variable-length extraction)
    qv = i[:, None].expand(L, K)[valid]
    kv = keys[valid]
    cnt = torch.bincount(kv, minlength=L)
    qlo = torch.full((L,), L, dtype=torch.long).scatter_reduce(
        0, kv, qv, reduce="amin", include_self=True)
    qhi = torch.full((L,), -1, dtype=torch.long).scatter_reduce(
        0, kv, qv, reduce="amax", include_self=True)
    has = cnt > 0
    # queries of key j are qlo + m*d (all share j's dilation group, distinct)
    assert torch.equal((qhi - qlo)[has], (d * (cnt - 1))[has]), (L, K, d)
    qlo = torch.where(has, qlo, torch.zeros_like(qlo)).to(torch.int32)
    cnt = cnt.to(torch.int32)
    M = max(1, int(cnt.max()))
    return dict(
        keys=keys.int(), valid=valid.int(), rel=rel.int(),
        base=base.int(), nvalid=nvalid.int(), relbase=relbase.int(),
        qlo=qlo, cnt=cnt, M=M,
    )


class _Geom:
    """Normalized 2D geometry (1D is handled as H=1, Kh=1)."""

    def __init__(self, H, W, ks, dil, causal, device):
        # built outside inference mode: a geometry cached under torch.inference_mode()
        # is reused later with autograd, which cannot save inference tensors
        with torch.inference_mode(False):
            self._build(H, W, ks, dil, causal, device)

    def _build(self, H, W, ks, dil, causal, device):
        self.H, self.W = H, W
        self.N = H * W
        self.Kh, self.Kw = ks
        self.KK = self.Kh * self.Kw
        self.dh, self.dw = dil
        th = _axis_tables_cpu(H, self.Kh, dil[0], causal[0])
        tw = _axis_tables_cpu(W, self.Kw, dil[1], causal[1])
        self.h = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in th.items()}
        self.w = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in tw.items()}
        self.Mh, self.Mw = th["M"], tw["M"]
        self.causal = any(causal)
        self.RW = 2 * self.Kw - 1
        self.RH = 2 * self.Kh - 1
        self._flat = None

    FLAT_BYTES_PER_SLOT = 17  # int64 keys + bool valid + int64 rel

    def nbytes(self) -> int:
        n = sum(t.numel() * t.element_size()
                for d in (self.h, self.w) for t in d.values() if torch.is_tensor(t))
        if self._flat is not None:
            n += sum(t.numel() * t.element_size() for t in self._flat)
        return n

    def flat_tables(self):
        """(keys[N,KK], valid[N,KK], rel[N,KK]) as int64/bool, for torch paths.
        Kept on the geometry unless they and its axis tables exceed the cache's byte budget."""
        if self._flat is not None:
            return self._flat
        with torch.inference_mode(False):
            flat = self._build_flat()
        if self.nbytes() + self.N * self.KK * self.FLAT_BYTES_PER_SLOT <= _GEOM_CACHE_BYTES:
            self._flat = flat
            _trim_cache(keep=self)
        return flat

    def _build_flat(self):
        h, w = self.h, self.w
        kh = h["keys"].long()[:, None, :, None]
        kw = w["keys"].long()[None, :, None, :]
        keys = (kh * self.W + kw).reshape(self.N, self.KK)
        vh = h["valid"].bool()[:, None, :, None]
        vw = w["valid"].bool()[None, :, None, :]
        valid = (vh & vw).reshape(self.N, self.KK)
        rh = h["rel"].long()[:, None, :, None]
        rw = w["rel"].long()[None, :, None, :]
        rel = (rh * self.RW + rw).reshape(self.N, self.KK)
        return keys, valid, rel


# least recently used geometries; each holds index tables on its device (the
# flat tables of the PyTorch path take 17 bytes per (query, window slot), ~6 MB
# for a 156 x 46 grid with a 7 x 7 kernel).  At most _GEOM_CACHE_SIZE entries and
# _GEOM_CACHE_BYTES bytes (all devices together).
_GEOM_CACHE = OrderedDict()
_GEOM_CACHE_SIZE = 32
_GEOM_CACHE_BYTES = 256 << 20


def _cache_bytes() -> int:
    return sum(g.nbytes() for g in _GEOM_CACHE.values())


def _trim_cache(keep=None):
    """Drop least recently used geometries (never ``keep``) until within both bounds."""
    while len(_GEOM_CACHE) > _GEOM_CACHE_SIZE or _cache_bytes() > _GEOM_CACHE_BYTES:
        victim = next((k for k, g in _GEOM_CACHE.items() if g is not keep), None)
        if victim is None:
            break
        del _GEOM_CACHE[victim]


def _get_geom(H, W, ks, dil, causal, device):
    key = (H, W, ks, dil, causal, str(device))
    geo = _GEOM_CACHE.get(key)
    if geo is None:
        geo = _Geom(H, W, ks, dil, causal, device)
        if geo.nbytes() > _GEOM_CACHE_BYTES:
            return geo  # larger than the whole cache: not kept, and nothing is dropped for it
        _GEOM_CACHE[key] = geo
        _trim_cache(keep=geo)
    else:
        _GEOM_CACHE.move_to_end(key)
    return geo


# --------------------------------------------------------------------------- #
# Triton kernels
#   Tensors are flattened to (B*heads, N, D) / (B*heads, N, KK), contiguous.
#   Each program handles a TH x TW tile of positions of one (batch, head)
#   ("space-aware" tiling as in NATTEN's tiled / GEMM-based kernels: a 2D query
#   tile shares most of its key halo, which then stays in L1), and unrolls the
#   loop over the kernel window.  Per-position index data (window base, number
#   of valid slots, rpb base) is loaded once per program; key positions are
#   computed arithmetically inside the loop.
# --------------------------------------------------------------------------- #
_MAX_D = 128

if _HAS_TRITON:

    @triton.jit
    def _tile_pos(pid, H, W, n_tw, TH: tl.constexpr, TW: tl.constexpr):
        tile_h = pid // n_tw
        tile_w = pid % n_tw
        i = tl.arange(0, TH * TW)
        ph = tile_h * TH + i // TW
        pw = tile_w * TW + i % TW
        pmask = (ph < H) & (pw < W)
        return ph, pw, pmask

    @triton.jit
    def _qk_kernel(
        q_ptr, k_ptr, out_ptr, rpb_ptr,
        base_h, nv_h, rb_h, base_w, nv_w, rb_w,
        H, W, KK, D, dil_h, dil_w, n_heads, RW, RHW, n_tw,
        Kh: tl.constexpr, Kw: tl.constexpr,
        HAS_RPB: tl.constexpr, CAUSAL: tl.constexpr, MASK_INF: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        """out[q, t] = <q[q], k[key(q, t)]> (+ rpb); invalid -> -inf / 0."""
        bh = tl.program_id(1).to(tl.int64)
        ph, pw, pmask = _tile_pos(tl.program_id(0), H, W, n_tw, TH, TW)
        N = H * W
        offs_q = (ph * W + pw).to(tl.int64)
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        m2 = pmask[:, None] & dmask[None, :]
        base = bh * N * D
        qv = tl.load(
            q_ptr + base + offs_q[:, None] * D + offs_d[None, :], mask=m2, other=0.0
        ).to(tl.float32)
        bh_ = tl.load(base_h + ph, mask=pmask, other=0)
        bw_ = tl.load(base_w + pw, mask=pmask, other=0)
        if CAUSAL:
            nvh = tl.load(nv_h + ph, mask=pmask, other=0)
            nvw = tl.load(nv_w + pw, mask=pmask, other=0)
        if HAS_RPB:
            rbh = tl.load(rb_h + ph, mask=pmask, other=0)
            rbw = tl.load(rb_w + pw, mask=pmask, other=0)
            rpb_base = rpb_ptr + (bh % n_heads) * RHW
        out_base = out_ptr + bh * N * KK + offs_q * KK
        for th in tl.static_range(Kh):
            krow = (bh_ + th * dil_h) * W
            for tw in tl.static_range(Kw):
                key = (krow + bw_ + tw * dil_w).to(tl.int64)
                if CAUSAL:
                    valid = pmask & (th < nvh) & (tw < nvw)
                    lmask = valid[:, None] & dmask[None, :]
                else:
                    lmask = m2
                kv = tl.load(
                    k_ptr + base + key[:, None] * D + offs_d[None, :],
                    mask=lmask, other=0.0,
                ).to(tl.float32)
                sc = tl.sum(qv * kv, axis=1)
                if HAS_RPB:
                    sc += tl.load(
                        rpb_base + (rbh + th) * RW + rbw + tw, mask=pmask, other=0.0
                    ).to(tl.float32)
                if CAUSAL:
                    if MASK_INF:
                        sc = tl.where(valid, sc, float("-inf"))
                    else:
                        sc = tl.where(valid, sc, 0.0)
                tl.store(
                    out_base + (th * Kw + tw),
                    sc.to(out_ptr.dtype.element_ty), mask=pmask,
                )

    @triton.jit
    def _av_kernel(
        a_ptr, v_ptr, out_ptr,
        base_h, nv_h, base_w, nv_w,
        H, W, KK, D, dil_h, dil_w, n_tw,
        Kh: tl.constexpr, Kw: tl.constexpr, CAUSAL: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        """out[q] = sum_t a[q, t] * v[key(q, t)]  (valid slots only)."""
        bh = tl.program_id(1).to(tl.int64)
        ph, pw, pmask = _tile_pos(tl.program_id(0), H, W, n_tw, TH, TW)
        N = H * W
        offs_q = (ph * W + pw).to(tl.int64)
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        m2 = pmask[:, None] & dmask[None, :]
        base = bh * N * D
        bh_ = tl.load(base_h + ph, mask=pmask, other=0)
        bw_ = tl.load(base_w + pw, mask=pmask, other=0)
        if CAUSAL:
            nvh = tl.load(nv_h + ph, mask=pmask, other=0)
            nvw = tl.load(nv_w + pw, mask=pmask, other=0)
        a_base = a_ptr + bh * N * KK + offs_q * KK
        acc = tl.zeros((TH * TW, BD), dtype=tl.float32)
        for th in tl.static_range(Kh):
            krow = (bh_ + th * dil_h) * W
            for tw in tl.static_range(Kw):
                key = (krow + bw_ + tw * dil_w).to(tl.int64)
                if CAUSAL:
                    ok = pmask & (th < nvh) & (tw < nvw)
                else:
                    ok = pmask
                a = tl.load(a_base + (th * Kw + tw), mask=ok, other=0.0).to(tl.float32)
                vv = tl.load(
                    v_ptr + base + key[:, None] * D + offs_d[None, :],
                    mask=ok[:, None] & dmask[None, :], other=0.0,
                ).to(tl.float32)
                acc += a[:, None] * vv
        tl.store(
            out_ptr + base + offs_q[:, None] * D + offs_d[None, :],
            acc.to(out_ptr.dtype.element_ty), mask=m2,
        )

    @triton.jit
    def _inv_kernel(
        w_ptr, src_ptr, out_ptr,
        qlo_h, cnt_h, base_h, qlo_w, cnt_w, base_w,
        H, W, KK, D, dil_h, dil_w, n_tw,
        Kw: tl.constexpr, Mh: tl.constexpr, Mw: tl.constexpr,
        TH: tl.constexpr, TW: tl.constexpr, BD: tl.constexpr,
    ):
        """out[j] = sum over (q, t) with key(q, t) == j, valid: w[q, t] * src[q]."""
        bh = tl.program_id(1).to(tl.int64)
        jh, jw, jmask = _tile_pos(tl.program_id(0), H, W, n_tw, TH, TW)
        N = H * W
        offs_j = (jh * W + jw).to(tl.int64)
        offs_d = tl.arange(0, BD)
        dmask = offs_d < D
        base = bh * N * D
        w_base = w_ptr + bh * N * KK
        qlh = tl.load(qlo_h + jh, mask=jmask, other=0)
        cth = tl.load(cnt_h + jh, mask=jmask, other=0)
        qlw = tl.load(qlo_w + jw, mask=jmask, other=0)
        ctw = tl.load(cnt_w + jw, mask=jmask, other=0)
        max_h = tl.max(cth, axis=0)
        max_w = tl.max(ctw, axis=0)
        acc = tl.zeros((TH * TW, BD), dtype=tl.float32)
        for mh in tl.static_range(Mh):
            if mh < max_h:
                qh = qlh + mh * dil_h
                okh = jmask & (mh < cth)
                th = (jh - tl.load(base_h + qh, mask=okh, other=0)) // dil_h
                for mw in tl.static_range(Mw):
                    if mw < max_w:
                        qw = qlw + mw * dil_w
                        ok = okh & (mw < ctw)
                        tw = (jw - tl.load(base_w + qw, mask=ok, other=0)) // dil_w
                        qi = (qh * W + qw).to(tl.int64)
                        wv = tl.load(
                            w_base + qi * KK + th * Kw + tw, mask=ok, other=0.0
                        ).to(tl.float32)
                        sv = tl.load(
                            src_ptr + base + qi[:, None] * D + offs_d[None, :],
                            mask=ok[:, None] & dmask[None, :], other=0.0,
                        ).to(tl.float32)
                        acc += wv[:, None] * sv
        tl.store(
            out_ptr + base + offs_j[:, None] * D + offs_d[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=jmask[:, None] & dmask[None, :],
        )


# Per-kernel defaults from sweeps on Turing (sm75, 2080 Ti, Triton 3.5/3.6) at the C2D-ST
# shapes (2D: H=156, W in {26, 46, 86}, D=24, K=7; 1D: L=180, D=16, K=31).
#                kind: (BQ, TW, num_warps) for 2D, (BQ, num_warps) for 1D
_DEFAULTS_2D = {"qk": (32, 8, 8), "av": (32, 8, 8), "inv": (32, 8, 8)}
_DEFAULTS_1D = {"qk": (64, 2), "av": (16, 2), "inv": (16, 8)}


def env_pow2(name: str, default: int) -> int:
    """Integer environment variable ``name`` (``default`` when unset) that must be a
    power of two: tile sizes (tl.arange) and num_warps."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = int(raw)
    except ValueError:
        val = 0
    if val < 1 or val & (val - 1):
        raise ValueError(f"{name} must be a power of two (1, 2, 4, ...), got {raw!r}")
    return val


def _cfg(geo, D, kind):
    """(TH, TW, BD, num_warps); env NA_TRITON_BQ / _TW / _NW override (powers of two)."""
    BD = max(16, triton.next_power_of_2(D))
    if geo.H == 1:
        bq, nw = _DEFAULTS_1D[kind]
        BQ = env_pow2("NA_TRITON_BQ", bq)
        return 1, BQ, BD, env_pow2("NA_TRITON_NW", nw)
    bq, tw, nw = _DEFAULTS_2D[kind]
    BQ = env_pow2("NA_TRITON_BQ", bq)
    TW = min(env_pow2("NA_TRITON_TW", tw), BQ, triton.next_power_of_2(geo.W))
    return BQ // TW, TW, BD, env_pow2("NA_TRITON_NW", nw)


def _grid(geo, TH, TW, BH):
    n_tw = triton.cdiv(geo.W, TW)
    return (triton.cdiv(geo.H, TH) * n_tw, BH), n_tw


def _tri_qk(q, k, geo, rpb, mask_inf):
    BH, N, D = q.shape
    out = torch.empty(BH, N, geo.KK, device=q.device, dtype=q.dtype)
    TH, TW, BD, nw = _cfg(geo, D, "qk")
    grid, n_tw = _grid(geo, TH, TW, BH)
    has_rpb = rpb is not None
    n_heads = rpb.shape[0] if has_rpb else 1
    rpb_arg = rpb.contiguous() if has_rpb else q
    h, w = geo.h, geo.w
    with torch.cuda.device(q.device):  # Triton launches on the current device
        _qk_kernel[grid](
            q, k, out, rpb_arg,
            h["base"], h["nvalid"], h["relbase"], w["base"], w["nvalid"], w["relbase"],
            geo.H, geo.W, geo.KK, D, geo.dh, geo.dw, n_heads, geo.RW, geo.RH * geo.RW,
            n_tw, Kh=geo.Kh, Kw=geo.Kw,
            HAS_RPB=has_rpb, CAUSAL=geo.causal, MASK_INF=mask_inf,
            TH=TH, TW=TW, BD=BD, num_warps=nw,
        )
    return out


def _tri_av(a, v, geo):
    BH, N, D = v.shape
    out = torch.empty(BH, N, D, device=v.device, dtype=v.dtype)
    TH, TW, BD, nw = _cfg(geo, D, "av")
    grid, n_tw = _grid(geo, TH, TW, BH)
    h, w = geo.h, geo.w
    with torch.cuda.device(v.device):
        _av_kernel[grid](
            a, v, out, h["base"], h["nvalid"], w["base"], w["nvalid"],
            geo.H, geo.W, geo.KK, D, geo.dh, geo.dw, n_tw,
            Kh=geo.Kh, Kw=geo.Kw, CAUSAL=geo.causal,
            TH=TH, TW=TW, BD=BD, num_warps=nw,
        )
    return out


def _tri_inv(wt, src, geo):
    BH, N, D = src.shape
    out = torch.empty(BH, N, D, device=src.device, dtype=src.dtype)
    TH, TW, BD, nw = _cfg(geo, D, "inv")
    grid, n_tw = _grid(geo, TH, TW, BH)
    h, w = geo.h, geo.w
    with torch.cuda.device(src.device):
        _inv_kernel[grid](
            wt, src, out, h["qlo"], h["cnt"], h["base"], w["qlo"], w["cnt"], w["base"],
            geo.H, geo.W, geo.KK, D, geo.dh, geo.dw, n_tw,
            Kw=geo.Kw, Mh=geo.Mh, Mw=geo.Mw,
            TH=TH, TW=TW, BD=BD, num_warps=nw,
        )
    return out


# --------------------------------------------------------------------------- #
# Pure PyTorch fallback (CPU, D > 128, or when Triton is unavailable)
# --------------------------------------------------------------------------- #
def _gather_nbr(x, keys):
    # x: (BH, N, D), keys: (N, KK) -> (BH, N, KK, D)
    BH, N, D = x.shape
    return x[:, keys.reshape(-1), :].reshape(BH, N, keys.shape[1], D)


def _torch_qk(q, k, geo, rpb, n_heads):
    keys, valid, rel = geo.flat_tables()
    attn = torch.einsum("bnd,bnkd->bnk", q, _gather_nbr(k, keys))
    if rpb is not None:
        bias = rpb.reshape(n_heads, -1)[:, rel]  # (heads, N, KK)
        attn = (attn.view(-1, n_heads, *attn.shape[1:]) + bias).flatten(0, 1)
    if geo.causal:
        attn = attn.masked_fill(~valid, float("-inf"))
    return attn


def _torch_av(a, v, geo):
    keys, valid, _ = geo.flat_tables()
    if geo.causal:
        a = a.masked_fill(~valid, 0)
    return torch.einsum("bnk,bnkd->bnd", a, _gather_nbr(v, keys))


# --------------------------------------------------------------------------- #
# Autograd functions (operate on flattened (B*heads, N, D) tensors)
# --------------------------------------------------------------------------- #
class _NAQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, rpb, geo):
        ctx.geo = geo
        ctx.has_rpb = rpb is not None
        ctx.save_for_backward(q, k)
        if rpb is not None:
            ctx.rpb_shape, ctx.rpb_dtype = rpb.shape, rpb.dtype
        return _tri_qk(q, k, geo, rpb, mask_inf=True)

    @staticmethod
    def backward(ctx, g):
        q, k = ctx.saved_tensors
        geo = ctx.geo
        g = g.contiguous()
        dq = dk = drpb = None
        if ctx.needs_input_grad[0]:
            dq = _tri_av(g, k, geo)  # invalid slots are skipped
        if ctx.needs_input_grad[1]:
            dk = _tri_inv(g, q, geo)
        if ctx.has_rpb and ctx.needs_input_grad[2]:
            _, _, rel = geo.flat_tables()
            n_heads = ctx.rpb_shape[0]
            gs = g.view(-1, n_heads, geo.N * geo.KK).sum(0, dtype=torch.float32)
            drpb = torch.zeros(
                n_heads, geo.RH * geo.RW, device=g.device, dtype=torch.float32
            )
            drpb.index_add_(1, rel.reshape(-1), gs)
            drpb = drpb.view(ctx.rpb_shape).to(ctx.rpb_dtype)
        return dq, dk, drpb, None


class _NAAV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, v, geo):
        ctx.geo = geo
        ctx.save_for_backward(a, v)
        return _tri_av(a, v, geo)

    @staticmethod
    def backward(ctx, g):
        a, v = ctx.saved_tensors
        geo = ctx.geo
        g = g.contiguous()
        da = dv = None
        if ctx.needs_input_grad[0]:
            da = _tri_qk(g, v, geo, None, mask_inf=False)
        if ctx.needs_input_grad[1]:
            dv = _tri_inv(a, g, geo)
        return da, dv, None


# --------------------------------------------------------------------------- #
# Public API (NATTEN 0.17 signatures / layouts)
# --------------------------------------------------------------------------- #
def _use_triton(*ts):
    return (
        all(triton_enabled(t) for t in ts)
        and ts[-1].shape[-1] <= _MAX_D
    )


def _check_rank(name, t, na_dim):
    if t.dim() != na_dim + 3:
        raise ValueError(f"{name} must be (B, heads, {'L' if na_dim == 1 else 'H, W'}, "
                         f"{'K' if name == 'attn' else 'D'}), got shape {tuple(t.shape)}")


def _qk_impl(query, key, kernel_size, dilation, is_causal, rpb, na_dim):
    ks, dil, causal = check_all_args(na_dim, kernel_size, dilation, is_causal)
    if rpb is not None and any(causal):
        raise NotImplementedError("rpb is not supported together with is_causal.")
    _check_rank("query", query, na_dim)
    if query.shape != key.shape:
        raise ValueError(f"q/k shape mismatch: {query.shape} vs {key.shape}")
    if query.device != key.device:
        raise ValueError(f"q/k on different devices: {query.device} vs {key.device}")
    B, nh = query.shape[:2]
    sp = query.shape[2:-1]
    D = query.shape[-1]
    if rpb is not None:
        want = (nh,) + tuple(2 * k - 1 for k in ks)
        if tuple(rpb.shape) != want:
            raise ValueError(f"rpb shape {tuple(rpb.shape)} != (heads, 2K-1, ...) {want}")
        if rpb.device != query.device:
            raise ValueError(f"rpb on {rpb.device}, query on {query.device}")
    if na_dim == 1:
        H, W = 1, sp[0]
        ks, dil, causal = (1,) + ks, (1,) + dil, (False,) + causal
    else:
        H, W = sp
    geo = _get_geom(H, W, ks, dil, causal, query.device)
    k_ = key.to(query.dtype)
    q2 = query.reshape(B * nh, H * W, D).contiguous()
    k2 = k_.reshape(B * nh, H * W, D).contiguous()
    if _use_triton(q2, k2):
        attn = _NAQK.apply(q2, k2, rpb, geo)
    else:
        attn = _torch_qk(q2, k2, geo, rpb, nh)
    return attn.view(B, nh, *sp, geo.KK)


def _av_impl(attn, value, kernel_size, dilation, is_causal, na_dim):
    ks, dil, causal = check_all_args(na_dim, kernel_size, dilation, is_causal)
    _check_rank("value", value, na_dim)
    _check_rank("attn", attn, na_dim)
    if attn.device != value.device:
        raise ValueError(f"attn/value on different devices: {attn.device} vs {value.device}")
    B, nh = value.shape[:2]
    sp = value.shape[2:-1]
    D = value.shape[-1]
    if na_dim == 1:
        H, W = 1, sp[0]
        ks, dil, causal = (1,) + ks, (1,) + dil, (False,) + causal
    else:
        H, W = sp
    geo = _get_geom(H, W, ks, dil, causal, value.device)
    if tuple(attn.shape) != (*value.shape[:-1], geo.KK):
        raise ValueError(f"attn shape {tuple(attn.shape)} != "
                         f"{(*value.shape[:-1], geo.KK)} (value shape without D, then K)")
    a2 = attn.to(value.dtype).reshape(B * nh, H * W, geo.KK).contiguous()
    v2 = value.reshape(B * nh, H * W, D).contiguous()
    if _use_triton(a2, v2):
        out = _NAAV.apply(a2, v2, geo)
    else:
        out = _torch_av(a2, v2, geo)
    return out.view(B, nh, *sp, D)


def na1d_qk(query, key, kernel_size, dilation=1, is_causal=False, rpb=None):
    return _qk_impl(query, key, kernel_size, dilation, is_causal, rpb, 1)


def na1d_av(attn, value, kernel_size, dilation=1, is_causal=False):
    return _av_impl(attn, value, kernel_size, dilation, is_causal, 1)


def na2d_qk(query, key, kernel_size, dilation=1, is_causal=False, rpb=None):
    return _qk_impl(query, key, kernel_size, dilation, is_causal, rpb, 2)


def na2d_av(attn, value, kernel_size, dilation=1, is_causal=False):
    return _av_impl(attn, value, kernel_size, dilation, is_causal, 2)


__all__ = ["check_all_args", "na1d_qk", "na1d_av", "na2d_qk", "na2d_av"]
