# Copyright 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""Attention modules of C2D-ST.

NAttn2DDecayRpbv1   2D neighborhood attention (backbone), rpb + value-side rpe
NAttn1DDecayRpbv1   1D neighborhood attention (final temporal stage)
AxialAttnStaticv1   axial attention (backbone): half the heads along frequency,
                    half along time, RoPE on both axes, NTK-scaled RoPE along time
GAttn1DStaticv1     global attention with RoPE (final temporal stage)

The neighborhood modules zero-pad q/k/v by kernel//2 on every side, run NATTEN
0.17-style neighborhood attention on the padded grid, and mask the window
positions that fall into the padding (so a border query sees fewer keys, as in
PCF-NAT).  On CUDA they compute the same function with the fused kernels of
``c2dst.nn.na_fused`` (no padding, no materialized attention weights); the
padded path runs on CPU, without Triton, on GPUs older than sm75, for head dim > 128,
or when the environment variable C2DST_NA_FUSED=0 or C2DST_NA_TRITON=0 is set (the
latter also replaces the Triton ops of the padded path by PyTorch gathers).  Global and axial attention use FlashAttention-2 when it is installed
and applicable (CUDA, fp16/bf16, sm80+), otherwise PyTorch SDPA.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from c2dst.nn import na_fused
from c2dst.nn.natten_triton import check_all_args, na1d_av, na1d_qk, na2d_av, na2d_qk

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except Exception:  # not installed / no CUDA build
    _flash_attn_func = None

_cc_cache = {}


def _flash_usable(q, k, v) -> bool:
    if _flash_attn_func is None or not q.is_cuda:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or not (q.dtype == k.dtype == v.dtype):
        return False
    idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if idx not in _cc_cache:
        _cc_cache[idx] = torch.cuda.get_device_capability(idx)
    return _cc_cache[idx][0] >= 8


def _use_na_fused(q) -> bool:
    """Fused Triton neighborhood attention on CUDA; C2DST_NA_FUSED=0 forces the
    padded NATTEN-style path (used for comparisons and on CPU)."""
    return os.environ.get("C2DST_NA_FUSED", "1") != "0" and na_fused.available(q)


def full_attention(q, k, v):
    """Unmasked scaled dot-product attention on (B, L, heads, D) tensors."""
    if _flash_usable(q, k, v):
        return _flash_attn_func(q, k, v)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0
    )
    return out.transpose(1, 2)


# --------------------------------------------------------------------------- #
# RoPE with NTK-aware extrapolation
# --------------------------------------------------------------------------- #
def rope_inv_freq(d_head: int, base: float = 500, n_head: int = 4) -> torch.Tensor:
    """Rotation rate of each channel pair, base ** (-2i / d_head) for pair i, the same
    for every head: (n_head, d_head // 2).  Stored as the ``pe`` buffers."""
    exponent = torch.arange(d_head // 2, dtype=torch.float32) * 2 / d_head
    rates = 1.0 / (base ** exponent)
    return rates.unsqueeze(0).expand(n_head, -1).clone()


def rope_cos_sin(rates: torch.Tensor, length: int):
    """cos and sin of the rotation angle position * rate, each (length, n_head, d_head // 2)
    in float32, for positions 0 .. length - 1."""
    pos = torch.arange(length, device=rates.device, dtype=torch.float32)
    angle = pos[:, None, None] * rates.float()[None]
    return torch.cos(angle), torch.sin(angle)


def ntk_scaled_freqs(pe, length: int, ref_length: int, d_head: int, base: float):
    """NTK-aware RoPE scaling for sequences longer than the training length."""
    ntk_scale = length / ref_length
    exponent = 1 + (1 + 2 / (d_head - 2)) * (math.log(ntk_scale) / math.log(base))
    pe_temp = torch.sign(pe) * pow(pe.abs(), exponent)
    return torch.where(pe.abs() >= 1, pe, pe_temp)


def rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the channel pairs (2i, 2i + 1) of x (B, L, n_head, d_head) by the angles
    whose cos / sin are given (L, n_head, d_head // 2); computed in float32, returned in
    the dtype of x."""
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def rope_qk(q: torch.Tensor, k: torch.Tensor, rates: torch.Tensor):
    """RoPE on queries and keys (B, L, n_head, d_head) with per-pair rates (n_head,
    d_head // 2) at positions 0 .. L - 1."""
    cos, sin = rope_cos_sin(rates, q.shape[1])
    return rope_rotate(q, cos, sin), rope_rotate(k, cos, sin)


class GAttn1DStaticv1(nn.Module):
    """Global self-attention over time with RoPE; (B, L, C) -> (B, L, C)."""

    def __init__(self, d_model: int, n_head: int, base: float = 500,
                 extra_len: int = 150):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        assert self.d_head * n_head == d_model, "d_model must be divisible by n_head"
        self.base = base
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.register_buffer("pe", rope_inv_freq(self.d_head, self.base, self.n_head))
        self.extra_len = extra_len

    def forward(self, x) -> torch.Tensor:
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, self.n_head, 3 * self.d_head)
        q, k, v = torch.split(qkv, [self.d_head, self.d_head, self.d_head], dim=-1)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        pe = self.pe
        if not self.training and L > self.extra_len:
            pe = ntk_scaled_freqs(pe, L, self.extra_len, self.d_head, self.base)
        rq, rk = rope_qk(q, k, pe)

        att = full_attention(rq, rk, v).reshape(B, L, C).contiguous()
        return self.proj(att)

    def extra_repr(self) -> str:
        return (f"base={self.base}, d_model={self.d_model}, d_head={self.d_head}, "
                f"n_head={self.n_head}, extra_len={self.extra_len}")


class AxialAttnStaticv1(nn.Module):
    """Axial self-attention on (B, T, F, C): the first half of the channels attends
    along F (tensor dimension 2; ``axis=1`` of axiswise_qkv, ``pe_1``), the second half along T
    (dimension 1; ``axis=2``, ``pe_2``), each with ``n_head`` heads."""

    def __init__(self, d_model: int, n_head: int, base: float = 500,
                 extra_len: int = 150):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // (n_head * 2)
        assert self.d_head * n_head * 2 == d_model, "d_model must be divisible by 2*n_head"
        self.base = base
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.register_buffer("pe_1", rope_inv_freq(self.d_head, self.base, self.n_head))
        self.register_buffer("pe_2", rope_inv_freq(self.d_head, self.base, self.n_head))
        self.extra_len = extra_len

    def axiswise_qkv(self, x, axis) -> torch.Tensor:
        B_old, H, W, C_qkv = x.shape
        if axis == 1:
            x = x.reshape(B_old * H, W, C_qkv)
        else:
            x = x.permute(0, 2, 1, 3).reshape(B_old * W, H, C_qkv)
        B, L, C_qkv = x.shape
        C = C_qkv // 3

        x = x.reshape(B, L, self.n_head, 3 * self.d_head)
        q, k, v = torch.split(x, [self.d_head, self.d_head, self.d_head], dim=-1)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        if axis == 1:
            pe = self.pe_1
        else:
            pe = self.pe_2
            if not self.training and L > self.extra_len:
                pe = ntk_scaled_freqs(pe, L, self.extra_len, self.d_head, self.base)
        rq, rk = rope_qk(q, k, pe)

        att = full_attention(rq, rk, v)
        if axis == 1:
            att = att.reshape(B_old, H, W, C)
        else:
            att = att.reshape(B_old, W, H, C).permute(0, 2, 1, 3)
        return att.contiguous()

    def forward(self, x) -> torch.Tensor:
        B, H, W, C = x.shape
        qkv = self.qkv(x).reshape(B, H, W, 3 * self.d_model)
        qkv_1, qkv_2 = torch.split(
            qkv, [3 * self.d_model // 2, 3 * self.d_model // 2], dim=-1
        )
        att = torch.cat([self.axiswise_qkv(qkv_1, 1), self.axiswise_qkv(qkv_2, 2)], dim=-1)
        return self.proj(att)

    def extra_repr(self) -> str:
        return (f"base={self.base}, d_model={self.d_model}, d_head={self.d_head}, "
                f"n_head={self.n_head}, extra_len={self.extra_len}")


# --------------------------------------------------------------------------- #
# Neighborhood attention with surrounding zero padding
# --------------------------------------------------------------------------- #
def _window_valid(L: int, K: int) -> torch.Tensor:
    """(L, K) bool: slot t of the window of query i (unpadded keys i - K//2 + t)
    lies inside [0, L).  On the grid zero-padded by K//2 the NATTEN window of
    every unpadded query is exactly this centred window, for any L >= 1."""
    pos = torch.arange(L)[:, None] - K // 2 + torch.arange(K)[None, :]
    return (pos >= 0) & (pos < L)


class NAttn2DDecayRpbv1(nn.Module):
    """2D neighborhood attention on (B, H, W, C) with relative position bias on the
    logits (``rpb``) and a learned value-side position embedding (``rpe``)."""

    def __init__(self, dim: int, n_head: int, kernel_size):
        super().__init__()
        kernel_size_, dilation_, is_causal_ = check_all_args(2, kernel_size, 1, False)
        self.n_head = n_head
        self.d_head = dim // self.n_head
        self.scale = self.d_head ** -0.5
        self.kernel_size = kernel_size_
        self.dilation = dilation_
        self.is_causal = is_causal_

        self.qkv = nn.Linear(dim, dim * 3)
        self.pad_h = self.kernel_size[0] // 2
        self.pad_w = self.kernel_size[1] // 2
        self.rpb = nn.Parameter(
            torch.zeros(n_head, 2 * self.kernel_size[0] - 1, 2 * self.kernel_size[1] - 1)
        )
        nn.init.trunc_normal_(self.rpb, std=0.02, mean=0.0, a=-0.04, b=0.04)
        self.rpb._no_weight_decay = True
        self.rpe = nn.Parameter(
            torch.zeros(n_head, self.kernel_size[0] * self.kernel_size[1], self.d_head)
        )
        nn.init.trunc_normal_(self.rpe, std=0.02, mean=0.0, a=-0.04, b=0.04)
        self.mask = None
        self.proj = nn.Linear(dim, dim)

    def extend_mask(self, x):
        """Cache the (1, 1, H+2p, W+2p, Kh*Kw) mask of window slots inside the
        unpadded grid, for the spatial size of the attention tensor ``x``."""
        if (self.mask is not None and self.mask.size(2) == x.size(2)
                and self.mask.size(3) == x.size(3)):
            if self.mask.device != x.device:
                self.mask = self.mask.to(device=x.device)
            return
        kh, kw = self.kernel_size
        H = x.size(2) - self.pad_h * 2
        W = x.size(3) - self.pad_w * 2
        vh = _window_valid(H, kh)  # (H, kh)
        vw = _window_valid(W, kw)  # (W, kw)
        mask = (vh[:, None, :, None] & vw[None, :, None, :]).to(torch.int32)
        mask = mask.reshape(1, 1, H, W, kh * kw)
        mask = F.pad(mask, (0, 0, self.pad_w, self.pad_w, self.pad_h, self.pad_h, 0, 0, 0, 0))
        self.mask = mask.to(device=x.device)

    def forward(self, x):
        B, H, W, C = x.shape
        qkv = self.qkv(x).reshape(B, H, W, self.n_head, 3 * self.d_head)
        qkv = qkv.permute(0, 3, 1, 2, 4)  # (B, n_head, H, W, 3*d_head)
        q, k, v = torch.split(qkv, [self.d_head, self.d_head, self.d_head], dim=-1)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        q = q * self.scale

        if _use_na_fused(q):
            x = na_fused.na2d_fused(q, k, v, self.rpb, self.rpe, self.kernel_size)
            x = x.permute(0, 2, 3, 1, 4).reshape(B, H, W, C).contiguous()
            return self.proj(x)

        pad = (0, 0, self.pad_w, self.pad_w, self.pad_h, self.pad_h, 0, 0, 0, 0)
        q = F.pad(q, pad)
        k = F.pad(k, pad)
        v = F.pad(v, pad)

        attn = na2d_qk(q, k, kernel_size=self.kernel_size, dilation=self.dilation,
                       is_causal=self.is_causal, rpb=self.rpb)
        self.extend_mask(attn)
        attn = attn.masked_fill(self.mask.eq(0), torch.finfo(attn.dtype).min)
        attn = attn.softmax(dim=-1)
        attn = attn.type_as(v)

        v_rpe = torch.einsum("bhftp,hpd->bhftd", attn, self.rpe)
        v_rpe = v_rpe[:, :, self.pad_h:-self.pad_h, self.pad_w:-self.pad_w, :]

        x = na2d_av(attn, v, kernel_size=self.kernel_size, dilation=self.dilation,
                    is_causal=self.is_causal)
        x = x[:, :, self.pad_h:-self.pad_h, self.pad_w:-self.pad_w, :]
        x += v_rpe
        x = x.permute(0, 2, 3, 1, 4).reshape(B, H, W, C).contiguous()
        return self.proj(x)

    def extra_repr(self) -> str:
        return f"d_head={self.d_head}, n_head={self.n_head}, kernel_size={self.kernel_size}"


class NAttn1DDecayRpbv1(nn.Module):
    """1D neighborhood attention on (B, L, C) with ``rpb`` and value-side ``rpe``."""

    def __init__(self, dim: int, n_head: int, kernel_size):
        super().__init__()
        kernel_size_, dilation_, is_causal_ = check_all_args(1, kernel_size, 1, False)
        self.n_head = n_head
        self.d_head = dim // self.n_head
        self.scale = self.d_head ** -0.5
        self.kernel_size = kernel_size_
        self.dilation = dilation_
        self.is_causal = is_causal_

        self.qkv = nn.Linear(dim, dim * 3)
        self.pad = self.kernel_size[0] // 2
        self.rpb = nn.Parameter(torch.zeros(n_head, 2 * self.kernel_size[0] - 1))
        nn.init.trunc_normal_(self.rpb, std=0.02, mean=0.0, a=-0.04, b=0.04)
        self.rpb._no_weight_decay = True
        self.rpe = nn.Parameter(torch.zeros(n_head, self.kernel_size[0], self.d_head))
        nn.init.trunc_normal_(self.rpe, std=0.02, mean=0.0, a=-0.04, b=0.04)
        self.mask = None
        self.proj = nn.Linear(dim, dim)

    def extend_mask(self, x):
        """Cache the (1, 1, L+2p, K) mask of window slots inside the unpadded sequence."""
        if self.mask is not None and self.mask.size(2) == x.size(2):
            if self.mask.device != x.device:
                self.mask = self.mask.to(device=x.device)
            return
        L = x.size(2) - self.pad * 2
        mask = _window_valid(L, self.kernel_size[0]).to(torch.int32)[None, None]
        mask = F.pad(mask, (0, 0, self.pad, self.pad, 0, 0, 0, 0))
        self.mask = mask.to(device=x.device)

    def forward(self, x):
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, self.n_head, 3 * self.d_head)
        qkv = qkv.permute(0, 2, 1, 3)  # (B, n_head, L, 3*d_head)
        q, k, v = torch.split(qkv, [self.d_head, self.d_head, self.d_head], dim=-1)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        q = q * self.scale

        if _use_na_fused(q):
            x = na_fused.na1d_fused(q, k, v, self.rpb, self.rpe, self.kernel_size)
            x = x.permute(0, 2, 1, 3).reshape(B, L, C).contiguous()
            return self.proj(x)

        pad = (0, 0, self.pad, self.pad, 0, 0, 0, 0)
        q = F.pad(q, pad)
        k = F.pad(k, pad)
        v = F.pad(v, pad)

        attn = na1d_qk(q, k, kernel_size=self.kernel_size, dilation=self.dilation,
                       is_causal=self.is_causal, rpb=self.rpb)
        self.extend_mask(attn)
        attn = attn.masked_fill(self.mask.eq(0), torch.finfo(attn.dtype).min)
        attn = attn.softmax(dim=-1)
        attn = attn.type_as(v)

        v_rpe = torch.einsum("bhlp,hpd->bhld", attn, self.rpe)
        v_rpe = v_rpe[:, :, self.pad:-self.pad, :]

        x = na1d_av(attn, v, kernel_size=self.kernel_size, dilation=self.dilation,
                    is_causal=self.is_causal)
        x = x[:, :, self.pad:-self.pad, :]
        x += v_rpe
        x = x.permute(0, 2, 1, 3).reshape(B, L, C).contiguous()
        return self.proj(x)

    def extra_repr(self) -> str:
        return f"d_head={self.d_head}, n_head={self.n_head}, kernel_size={self.kernel_size}"


def na_path(device, head_dim: int) -> str:
    """Neighborhood-attention path that NAttn2DDecayRpbv1 / NAttn1DDecayRpbv1 take for
    queries on ``device`` with head dim ``head_dim``: 'cpu', 'cuda-triton-fused' (the fused
    kernel), 'cuda-triton-unfused' (padded path with the Triton ops, e.g. C2DST_NA_FUSED=0)
    or 'cuda-no-triton' (padded path with PyTorch gathers: no Triton, a GPU older than sm75,
    C2DST_NA_TRITON=0 or head dim > 128).  The same tests as the modules' forward."""
    return _na_path_of(torch.empty(1, 1, 1, head_dim, device=device))


def _na_path_of(q) -> str:
    from c2dst.nn.natten_triton import _use_triton

    if not q.is_cuda:
        return "cpu"
    if _use_na_fused(q):
        return "cuda-triton-fused"
    if _use_triton(q, q):
        return "cuda-triton-unfused"
    return "cuda-no-triton"


def model_na_path(model: nn.Module, device) -> str:
    """The neighborhood-attention path of ``model`` on ``device`` (``na_path`` of its
    neighborhood-attention modules); raises if they would take different paths."""
    dims = sorted({m.d_head for m in model.modules()
                   if isinstance(m, (NAttn2DDecayRpbv1, NAttn1DDecayRpbv1))})
    if not dims:
        raise ValueError("model has no neighborhood-attention modules")
    paths = {na_path(device, d) for d in dims}
    if len(paths) > 1:
        raise ValueError(f"neighborhood-attention modules of head dims {dims} take different "
                         f"paths on {device}: {sorted(paths)}")
    return paths.pop()
