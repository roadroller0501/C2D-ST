"""WeSpeaker (master, 2026-09) integration for C2D-ST.

``register()`` makes stock WeSpeaker accept

    model: C2DST                         (encoder + pooling + projector of C2D-ST)
    dataset_args.frontend: melspec_torch_fix
    optimizer: C2DSTAdamW                (AdamW without weight decay on biases,
                                          norms, rpb, LayerScale, aggregation weights,
                                          SphereFace2 bias, as ESPnet's exclude_weight_decay)
    scheduler: CosineAnnealingWarmupRestartsFix   (ESPnet's, per optimizer update)

The training launcher additionally swaps in an ESPnet-style update loop
(gradient accumulation, grad clipping, bf16/fp16 AMP; c2dst.wespeaker.executor)
and ESPnet's crop / augmentation stages (c2dst.wespeaker.augment); see
docs/wespeaker_training.md.

    torchrun --nproc_per_node=4 -m c2dst.wespeaker.train --config conf.yaml ...   (wespeaker/bin/train.py arguments)
    python -m c2dst.wespeaker.extract --config conf.yaml ...   (wespeaker/bin/extract.py arguments)
    python -m c2dst.wespeaker.convert_espnet --checkpoint ... --config ... --output ...
"""
import torch
import torch.nn as nn

from c2dst.model import LMFT_CONFIG, build_component

MODEL_NAME = "C2DST"
FRONTEND_NAME = "melspec_torch_fix"


class C2DSTSpeakerModel(nn.Module):
    """features (B, T, F) -> embedding (B, D); WeSpeaker adds .frontend / .projection.

    Submodule names match ESPnet's ESPnetSpeakerModel (encoder / pooling /
    projector), so ESPnet weights map 1:1 (only ``loss.*`` -> ``projection.*``).
    """

    def __init__(self, feat_dim: int = 80, embed_dim: int = 192,
                 encoder_conf: dict = None, exclude_weight_decay: bool = True):
        super().__init__()
        if encoder_conf is None:
            encoder_conf = LMFT_CONFIG["encoder_conf"]
        self.encoder = build_component("encoder", "redimnat1_encoder", encoder_conf,
                                       input_size=feat_dim)
        self.pooling = build_component("pooling", "chn_attn_stat_legacy",
                                       input_size=self.encoder.output_size())
        self.projector = build_component("projector", "rawnet3",
                                         {"output_size": embed_dim},
                                         input_size=self.pooling.output_size())
        if exclude_weight_decay:  # honoured by C2DSTAdamW
            from c2dst.wespeaker.optim import mark_no_weight_decay

            mark_no_weight_decay(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.pooling(self.encoder(x)))


def melspec_torch_fix_frontend(sample_rate: int = 16000, **conf):
    """C2D-ST log-Mel frontend, built the way WeSpeaker builds frontends
    (``cls(**<frontend>_args, sample_rate=...)``).  Its state_dict keys stay
    ``frontend.*`` as in ESPnet."""
    if sample_rate != 16000:
        raise ValueError("melspec_torch_fix is defined for 16 kHz input")
    return build_component("frontend", "melspec_torch_fix", conf)


_REGISTERED = False


def register():
    """Patch WeSpeaker's model / frontend / projection / optimizer / scheduler
    lookup (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    import sys

    from c2dst.wespeaker import compat

    compat.install()  # torchaudio.sox_effects for speed perturbation (torchaudio >= 2.9)

    import wespeaker.frontend as wfe
    import wespeaker.models.projections as wproj
    import wespeaker.models.speaker_model as wsm
    import wespeaker.utils.schedulers as wsched

    from c2dst.wespeaker.optim import C2DSTAdamW, mark_no_weight_decay
    from c2dst.wespeaker.scheduler import CosineAnnealingWarmupRestartsFix

    orig_model = wsm.get_speaker_model
    orig_proj = wproj.get_projection

    def get_projection(conf):
        projection = orig_proj(conf)
        mark_no_weight_decay(projection)  # SphereFace2.bias, as in ESPnet
        return projection

    def get_speaker_model(model_name: str):
        if model_name == MODEL_NAME:
            return C2DSTSpeakerModel
        return orig_model(model_name)

    wsm.get_speaker_model = get_speaker_model
    wproj.get_projection = get_projection
    torch.optim.C2DSTAdamW = C2DSTAdamW
    wfe.frontend_class_dict[FRONTEND_NAME] = melspec_torch_fix_frontend
    wsched.CosineAnnealingWarmupRestartsFix = CosineAnnealingWarmupRestartsFix
    # wespeaker/bin/* bound the originals with "from ... import"
    for name, mod in list(sys.modules.items()):
        if name.startswith("wespeaker.") and mod is not None:
            if getattr(mod, "get_speaker_model", None) is orig_model:
                mod.get_speaker_model = get_speaker_model
            if getattr(mod, "get_projection", None) is orig_proj:
                mod.get_projection = get_projection
    _REGISTERED = True
