# Copyright 2026 Seongwook Ham
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""C2D-ST encoder (ESPnet name ``redimnat1_encoder``, class ``RedimNATv1``).

log-Mel (B, T, 80) -> 2D conv stem -> 5 spectral-temporal stages (16 blocks:
neighborhood attention + one axial-attention block per stage), each fed by a
learned weighted sum of all earlier stage outputs -> weighted sum of all 6
outputs -> BN -> Linear(2560 -> 144) -> final 1D stage (8 blocks: 1D neighborhood
attention, global attention every 4th block) -> concat of the stage input and
all 8 block outputs (B, 1296, T/2).

Only the configuration released with the paper is implemented.  The constructor
keeps every key of ``encoder_conf`` in the released configs; the keys that
selected between experimental variants accept only the released value.
"""
import math
from functools import partial

import torch
import torch.nn as nn

from c2dst.nn.attention import (
    AxialAttnStaticv1,
    GAttn1DStaticv1,
    NAttn1DDecayRpbv1,
    NAttn2DDecayRpbv1,
)
from c2dst.nn.layers import (
    BatchNorm1d,
    BatchNorm2d,
    EncoderLayer,
    LayerNorm,
    MlpSwiglu,
    reorder,
    to1d,
    weight1d,
    weight2d,
)

# stage_config "s5_d2-2_s_16l_k7_div24_div48_g1":
# (freq stride, channels, (num_blocks, kernel_2d, na_heads, axial_heads, axial block ids))
STAGES = {
    "s5_d2-2_s_16l_k7_div24_div48_g1": [
        (1, 48, (3, (7, 7), 2, 1, (2,))),
        (2, 72, (3, (7, 7), 3, 1, (2,))),
        (1, 96, (3, (7, 7), 4, 2, (2,))),
        (1, 144, (3, (7, 7), 6, 3, (2,))),
        (2, 192, (4, (7, 7), 8, 4, (3,))),
    ],
}

# encoder_conf keys that chose between research variants: only these values exist here
_FIXED = dict(
    na_type_2d="nattn2d_decay_rpb_v1",
    ga_type_2d="axial_static_v1",
    ffn_2d_type="swiglu",
    redim_stem_norm_in_type="bn",
    redim_proj_norm_in_type="bn",
    redim_proj_norm_out_type="bn",
    redim_fin_norm_type="bn",
    redim_block_norm_type="ln",
    redim_aggregation_type="ws2d",
    redim_post_post_norm=False,
    mfa_freq=1,
    nattn_type_1d="nattn1d_decay_rpb_v1",
    gattn_type_1d="gattn1d_static_v1",
    norm_1d_type="ln",
    ffn_1d_type="swiglu",
    fin_norm_1d_type="identity",
    drop_path_policy="linear",
    activation_type="swish",
    init_style="v5",
    mfa=True,
    extra_type="ntk",
)


class RedimNATv1(nn.Module):
    """(B, T, input_size) features -> (B, output_size(), T // 2) frame embeddings."""

    def __init__(
        self,
        input_size: int,
        # 2D backbone
        stem_size: int = 32,
        stem_kernel_size=(3, 2),
        stem_stride=(1, 2),
        stem_padding=(1, 0),
        stage_config: str = "s5_d2-2_s_16l_k7_div24_div48_g1",
        redim_mult: int = 4,
        ls_init_2d: float = 1e-5,
        # final 1D stage
        output_size_1d: int = 144,
        nattn_heads_1d: int = 9,
        gattn_heads_1d: int = 3,
        linear_units_1d: int = 576,
        kernel_size_1d: int = 31,
        num_blocks_1d: int = 8,
        gattn_freq_1d: int = 4,
        ls_init_1d: float = 1e-5,
        # shared
        drop_path_rate: float = 0.1,
        extra_len: int = 150,
        **fixed,
    ):
        super().__init__()
        for key, value in fixed.items():
            if key not in _FIXED:
                raise TypeError(f"unknown encoder option {key!r}")
            if value != _FIXED[key]:
                raise ValueError(
                    f"{key}={value!r} is not part of the released C2D-ST model "
                    f"(only {_FIXED[key]!r})"
                )
        if stage_config not in STAGES:
            raise ValueError(f"stage_config={stage_config!r}: only {list(STAGES)}")
        stages_setup = STAGES[stage_config]

        self.activation = nn.SiLU(inplace=True)
        self.ls_init_2d = ls_init_2d
        self.ls_init_1d = ls_init_1d
        self.extra_len = extra_len
        self.stem_kernel_size = stem_kernel_size
        self.stem_stride = stem_stride
        self.stem_padding = stem_padding
        self.redim_mult = redim_mult
        self.output_size_1d = output_size_1d

        num_blocks_2d = sum(num for _, _, (num, *_) in stages_setup)
        total = num_blocks_2d + num_blocks_1d
        # stochastic depth rate grows linearly with depth (mean drop_path_rate)
        self.dpr = [2 * drop_path_rate * i / (total - 1) for i in range(total)]

        self.build(input_size, stem_size, stages_setup)

        self.redim_fin_norm = nn.ModuleList([BatchNorm1d(self.stem_out_c, -1)])
        self.redim_fin_proj = nn.ModuleList([nn.Linear(self.stem_out_c, output_size_1d)])

        nattn_1d = partial(NAttn1DDecayRpbv1, output_size_1d, nattn_heads_1d,
                           kernel_size=kernel_size_1d)
        gattn_1d = partial(GAttn1DStaticv1, output_size_1d, gattn_heads_1d,
                           extra_len=extra_len)
        ffn_1d = partial(MlpSwiglu, output_size_1d, linear_units_1d,
                         act_layer=self.activation)
        self.encoders1d = nn.ModuleList([
            EncoderLayer(
                output_size_1d,
                ls_init=ls_init_1d,
                dpr=self.dpr.pop(0),
                norm_layer=LayerNorm,
                attn_layer=gattn_1d if (i + 1) % gattn_freq_1d == 0 else nattn_1d,
                ffn_layer=ffn_1d,
            )
            for i in range(num_blocks_1d)
        ])
        # multi-layer feature aggregation: stage input + every block output
        self._output_size = output_size_1d * (num_blocks_1d + 1)

        self.init_weights()

    def init_weights(self):
        # PyTorch's default Conv/Linear init (kaiming_uniform, a=sqrt(5)), zero bias
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), mode="fan_in",
                                         nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def build(self, F, C, stages_setup):
        c, f = C, F
        self.num_stages = len(stages_setup)
        self.stem = nn.Sequential(
            nn.Conv2d(1, c, self.stem_kernel_size, stride=self.stem_stride,
                      padding=self.stem_padding, bias=False),
            BatchNorm2d(c),
            reorder(),
            to1d(),
        )

        num_feats_to_weight = 1
        for stage_ind, (stride, outchannel, block_setup) in enumerate(stages_setup):
            # frequency downsampling by folding `stride` bins into the channels
            c = c * stride
            assert f % stride == 0
            f = f // stride

            layers = [weight2d(N=num_feats_to_weight, f=f, c=c,
                               requires_grad=num_feats_to_weight > 1)]
            if num_feats_to_weight > 1:
                layers.append(BatchNorm2d(c, -1))
            layers.append(nn.Linear(c, outchannel))

            num_blocks, kernel_size_2d, nattn_head_2d, gattn_head_2d, gattn_ids = block_setup
            ffn_layer = partial(MlpSwiglu, outchannel, outchannel * self.redim_mult,
                                act_layer=self.activation)
            for block_ind in range(num_blocks):
                if block_ind in gattn_ids:
                    attn_layer = partial(AxialAttnStaticv1, outchannel, gattn_head_2d,
                                         extra_len=self.extra_len)
                else:
                    attn_layer = partial(NAttn2DDecayRpbv1, outchannel, nattn_head_2d,
                                         kernel_size=kernel_size_2d)
                layers.append(EncoderLayer(
                    outchannel,
                    ls_init=self.ls_init_2d,
                    dpr=self.dpr.pop(0),
                    norm_layer=LayerNorm,
                    attn_layer=attn_layer,
                    ffn_layer=ffn_layer,
                ))
            layers.append(BatchNorm2d(outchannel, -1))
            layers.append(nn.Linear(outchannel, c, bias=False))
            layers.append(to1d())
            setattr(self, f"stage{stage_ind}", nn.Sequential(*layers))
            num_feats_to_weight += 1

        self.stem_out_c = c * f
        self.redim_fin_aggregation = nn.ModuleList([
            weight1d(N=num_feats_to_weight, c=self.stem_out_c,
                     requires_grad=num_feats_to_weight > 1)
        ])

    def output_size(self) -> int:
        return self._output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, 1, F, T)
        x = x.unsqueeze(1).transpose(2, 3).contiguous()
        outputs_1d = [self.stem(x)]  # (B, T', F*C)
        for stage_ind in range(self.num_stages):
            outputs_1d.append(getattr(self, f"stage{stage_ind}")(outputs_1d))

        x = self.redim_fin_aggregation[0](outputs_1d)
        x = self.redim_fin_proj[0](self.redim_fin_norm[0](x))  # (B, T', output_size_1d)
        intermediate_outs = [x]
        for encoder_layer in self.encoders1d:
            x = encoder_layer(x)
            intermediate_outs.append(x)
        x = torch.cat(intermediate_outs, dim=-1)
        return x.transpose(1, 2)  # (B, output_size, T')

    def extra_repr(self) -> str:
        return (
            f"output_size={self._output_size}, stem_kernel_size={self.stem_kernel_size}, "
            f"stem_stride={self.stem_stride}, stem_padding={self.stem_padding}, "
            f"ls_init_2d={self.ls_init_2d}, ls_init_1d={self.ls_init_1d}"
        )
