# Adapted from ESPnet (Apache 2.0): espnet2/spk/pooling/chn_attn_stat_pooling.py and
# espnet2/spk/projector/rawnet3_projector.py, as in ESPnet-SPK 202402.
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""Channel-attentive statistics pooling (ECAPA-TDNN) and the RawNet3 projector,
as in ESPnet-SPK 202402 (the version the released checkpoints were trained with).
"""
from typing import Optional

import torch
import torch.nn as nn

# shortest C2D-ST input (16 kHz samples): 480 samples -> 4 Mel frames -> 2 frames
# after the stem's time stride 2, the fewest statistics pooling accepts
MIN_SAMPLES = 480


class ChnAttnStatPooling(nn.Module):
    """(B, D, T) -> (B, 2D).

    The global context fed to the attention uses the ESPnet <= 202402 standard
    deviation (unbiased variance, clamp(min=1e-4)); ESPnet >= 202409 changed it to
    the biased one, which the released weights were not trained with.
    """

    def __init__(self, input_size: int = 1536):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(input_size * 3, 128, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, input_size, kernel_size=1),
        )
        self.softmax = nn.Softmax(dim=2)
        self._output_size = input_size * 2

    def output_size(self):
        return self._output_size

    def forward(self, x: torch.Tensor,
                feat_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        T = x.size(-1)
        if T < 2:
            # one frame: the unbiased std below would be NaN
            raise ValueError(
                f"statistics pooling needs at least 2 frames, got {T}; the C2D-ST "
                f"encoder gives 2 frames from {MIN_SAMPLES} samples "
                f"({MIN_SAMPLES / 16000:g} s at 16 kHz)")
        if feat_lengths is not None:
            # statistics over the valid (unpadded) frames only
            feat_lengths = feat_lengths.to(x.device)
            mask = torch.arange(T, device=x.device)[None, None, :] < feat_lengths[:, None, None]
            n = feat_lengths.view(-1, 1, 1).clamp(min=1)
            mean = x.masked_fill(~mask, 0).sum(dim=-1, keepdim=True) / n
            sq_dev = ((x - mean).masked_fill(~mask, 0) ** 2).sum(dim=-1, keepdim=True)
            std = torch.sqrt((sq_dev / (n - 1).clamp(min=1)).clamp(min=1e-4, max=1e4))
            global_x = torch.cat((x, mean.repeat(1, 1, T), std.repeat(1, 1, T)), dim=1)
        else:
            global_x = torch.cat(
                (
                    x,
                    torch.mean(x, dim=2, keepdim=True).repeat(1, 1, T),
                    torch.sqrt(
                        torch.var(x, dim=2, keepdim=True).clamp(min=1e-4, max=1e4)
                    ).repeat(1, 1, T),
                ),
                dim=1,
            )

        w = self.attention(global_x)
        if feat_lengths is not None:
            padding_mask = torch.arange(T, device=x.device)[None, :] >= feat_lengths[:, None]
            w = w.masked_fill(padding_mask.unsqueeze(1), torch.finfo(w.dtype).min)
        w = self.softmax(w)

        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4, max=1e4))
        return torch.cat((mu, sg), dim=1)


class RawNet3Projector(nn.Module):
    """BatchNorm1d + Linear: pooled statistics -> speaker embedding."""

    def __init__(self, input_size, output_size=192):
        super().__init__()
        self._output_size = output_size
        self.bn = nn.BatchNorm1d(input_size)
        self.fc = nn.Linear(input_size, output_size)

    def output_size(self):
        return self._output_size

    def forward(self, x):
        return self.fc(self.bn(x))
