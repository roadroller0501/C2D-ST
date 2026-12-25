# Copyright 2023 Jee-weon Jung (ESPnet melspec_torch), 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""Log-Mel frontend (ESPnet name ``melspec_torch_fix``).

16 kHz waveform -> pre-emphasis (0.97, reflect-padded) -> |STFT|^2 (n_fft 512,
Hamming window 400, hop 160) -> 80 HTK-Mel bands 20-7600 Hz -> log(x + 1e-6) ->
per-utterance mean/variance normalisation over time.  Always computed in fp32
with autocast disabled.
"""
from typing import Tuple

import torch
import torch.nn.functional as F
import torchaudio as ta


class MelSpectrogramTorchFix(torch.nn.Module):
    """(B, samples) waveform -> ((B, frames, n_mels) features, (B,) frame counts)."""

    def __init__(
        self,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        f_min: int = 20,
        f_max: int = 7600,
        n_mels: int = 80,
        preemp: bool = True,
        log: bool = True,
        normalize: str = "mvn",
    ):
        super().__init__()
        if not (preemp is True and log is True and normalize == "mvn"):
            raise ValueError("the released C2D-ST frontend uses preemp=True, log=True, "
                             "normalize='mvn'")
        self.n_mels = n_mels
        self.register_buffer(
            "flipped_filter", torch.FloatTensor([-0.97, 1.0]).unsqueeze(0).unsqueeze(0)
        )
        self.transform = ta.transforms.MelSpectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            window_fn=torch.hamming_window,
            mel_scale="htk",
        )

    def forward(
        self, input: torch.Tensor, input_length: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert input.dim() == 2, "input must be (batch, samples)"
        inputdtype = input.dtype
        input = input.float()
        with torch.no_grad(), torch.autocast(device_type=input.device.type, enabled=False):
            # pre-emphasis y[n] = x[n] - 0.97 x[n-1], reflect padding keeps the length
            # (two multiply-adds: same result as conv1d with flipped_filter)
            x = F.pad(input.unsqueeze(1), (1, 0), "reflect")
            w = self.flipped_filter.view(-1)
            x = (w[0] * x[..., :-1] + w[1] * x[..., 1:]).squeeze(1)
            x = self.transform(x)
            x = torch.log(x + 1e-6)
            x = (x - torch.mean(x, dim=-1, keepdim=True)) / (
                torch.std(x, dim=-1, keepdim=True) + 1e-8
            )
        input_length = torch.Tensor([x.size(-1)]).repeat(x.size(0))
        x = x.to(inputdtype)
        return x.permute(0, 2, 1), input_length

    def output_size(self) -> int:
        return self.n_mels

    def extra_repr(self):
        t = self.transform
        return (f"n_fft={t.n_fft}, win_length={t.win_length}, hop_length={t.hop_length}, "
                f"f_min={t.f_min}, f_max={t.f_max}, n_mels={t.n_mels}, window=hamming, "
                f"mel_scale=htk, preemp=0.97, log, normalize=mvn")
