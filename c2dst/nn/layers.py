# Copyright 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
#
# Two parts are adapted from other projects (marked at the classes):
# * DropPath: timm (https://github.com/huggingface/pytorch-image-models,
#   timm/layers/drop.py), Copyright 2020 Ross Wightman, Apache License 2.0.
# * reorder, to1d, weight1d, weight2d: ReDimNet (https://github.com/IDRnD/redimnet,
#   redimnet/layers/redim_structural.py: to1d, to2d, weigth1d), under the MIT License:
#
# MIT License
#
# Copyright (c) 2024 ID R&D, Inc.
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
"""Building blocks of the C2D-ST encoder.

Class and attribute names follow the ESPnet-SPK code the released checkpoints
were trained with, so their state_dict keys load without renaming.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.LayerNorm):
    """LayerNorm over the last dimension, eps 1e-6."""

    def __init__(self, nout):
        super().__init__(nout, eps=1e-6)


class BatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d (eps 1e-6) over dimension ``dim`` (channels-last when dim=-1)."""

    def __init__(self, nout, dim=1):
        super().__init__(nout, eps=1e-6, momentum=0.1)
        self.dim = dim

    def forward(self, x):
        if self.dim == 1:
            return super().forward(x)
        return super().forward(x.transpose(1, self.dim)).transpose(1, self.dim)


class BatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d (eps 1e-6) over dimension ``dim`` (channels-last when dim=-1)."""

    def __init__(self, nout, dim=1):
        super().__init__(nout, eps=1e-6, momentum=0.1)
        self.dim = dim

    def forward(self, x):
        if self.dim == 1:
            return super().forward(x)
        return super().forward(x.transpose(1, self.dim)).transpose(1, self.dim)


class LayerScale(nn.Module):
    def __init__(self, nout, ls_init=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(ls_init * torch.ones(nout))
        self.gamma._no_weight_decay = True

    def forward(self, x):
        return x * self.gamma


class DropPath(nn.Module):
    """Stochastic depth per sample.  Adapted from timm's drop_path / DropPath
    (Apache 2.0, Copyright 2020 Ross Wightman; see the file header)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x.clone()
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        random_tensor.div_(keep_prob)
        return x * random_tensor

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"


class MlpSwiglu(nn.Module):
    """SwiGLU feed-forward; hidden width is 2/3 of ``hidden_features``."""

    def __init__(self, in_features, hidden_features, act_layer):
        super().__init__()
        self.hidden_features = int(hidden_features * 2 // 3)
        self.fc1 = nn.Linear(in_features, 2 * self.hidden_features)
        self.act = act_layer
        self.fc2 = nn.Linear(self.hidden_features, in_features)

    def forward(self, x):
        x = self.fc1(x)
        x1, x2 = torch.split(x, [self.hidden_features, self.hidden_features], dim=-1)
        x = self.act(x1.clone()) * x2
        return self.fc2(x)


class EncoderLayer(nn.Module):
    """Pre-norm block: x + DropPath(LayerScale(attn(norm(x)))), same for the FFN."""

    def __init__(self, size, ls_init, dpr, norm_layer, attn_layer, ffn_layer):
        super().__init__()
        self.attn = attn_layer()
        self.ffn = ffn_layer()
        self.norm1 = norm_layer(size)
        self.norm2 = norm_layer(size)
        self.drop_path = DropPath(dpr) if dpr > 0.0 else nn.Identity()
        self.ls_1 = LayerScale(size, ls_init=ls_init)
        self.ls_2 = LayerScale(size, ls_init=ls_init)

    def forward(self, x):
        x = x + self.drop_path(self.ls_1(self.attn(self.norm1(x))))
        x = x + self.drop_path(self.ls_2(self.ffn(self.norm2(x))))
        return x


# --------------------------------------------------------------------------- #
# Stage aggregation, adapted from ReDimNet (MIT License, Copyright (c) 2024 ID R&D,
# Inc.; notice in the file header): tensors move between stages as (B, T, F*C)
# --------------------------------------------------------------------------- #
class reorder(nn.Module):
    """(B, C, F, T) -> (B, T, F, C)"""

    def forward(self, x):
        return x.transpose(1, -1).contiguous()


class to1d(nn.Module):
    """(B, T, F, C) -> (B, T, F*C)"""

    def forward(self, x):
        b, t, f, c = x.size()
        return x.reshape((b, t, f * c)).contiguous()


class weight1d(nn.Module):
    """Softmax-weighted sum of N inputs (B, T, C), weights per input and channel."""

    def __init__(self, N, c, requires_grad=True):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1, N, 1, c), requires_grad=requires_grad)
        self.w._no_weight_decay = True

    def forward(self, xs):
        w = F.softmax(self.w, dim=1)
        xs = torch.cat([t.unsqueeze(1) for t in xs], dim=1)
        xs *= w
        return xs.sum(dim=1).contiguous()


class weight2d(nn.Module):
    """Softmax-weighted sum of N inputs (B, T, F*C) -> (B, T, F, C), weights per
    input and channel (shared over frequency)."""

    def __init__(self, N, f, c, requires_grad=True):
        super().__init__()
        self.N, self.f, self.c = N, f, c
        self.w = nn.Parameter(torch.zeros(1, N, 1, 1, c), requires_grad=requires_grad)
        self.w._no_weight_decay = True

    def forward(self, xs):
        w = F.softmax(self.w, dim=1)
        cat_list = []
        for x in xs:
            b, t, fc = x.size()
            assert fc == self.f * self.c
            cat_list.append(x.reshape(b, t, self.f, self.c).unsqueeze(1))
        xs = torch.cat(cat_list, dim=1)
        xs *= w
        return xs.sum(dim=1).contiguous()

    def extra_repr(self) -> str:
        return f"w={tuple(self.w.size())},"
