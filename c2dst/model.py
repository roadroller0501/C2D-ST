"""C2D-ST speaker model assembled from its five components.

Component names follow the ESPnet config keys (frontend / encoder / pooling /
projector / loss) and the attribute names follow ESPnet's ``ESPnetSpeakerModel``,
so ESPnet checkpoints load with ``strict=True`` and no key renaming.
"""
import copy
import importlib
import re
from typing import Optional, Union

import torch
import torch.nn as nn
import yaml

from c2dst.nn.pooling import MIN_SAMPLES

# config name -> "module:Class"
REGISTRY = {
    "frontend": {"melspec_torch_fix": "c2dst.nn.frontend:MelSpectrogramTorchFix"},
    "encoder": {"redimnat1_encoder": "c2dst.nn.encoder:RedimNATv1"},
    "pooling": {
        # "chn_attn_stat" in ESPnet <= 202402 configs, "chn_attn_stat_legacy" in
        # configs for ESPnet >= 202409 (whose own chn_attn_stat changed the std);
        # see check_pooling()
        "chn_attn_stat": "c2dst.nn.pooling:ChnAttnStatPooling",
        "chn_attn_stat_legacy": "c2dst.nn.pooling:ChnAttnStatPooling",
    },
    "projector": {"rawnet3": "c2dst.nn.pooling:RawNet3Projector"},
    "loss": {"sphereface2": "c2dst.nn.loss:SphereFace2"},
}

# Model part of recipes/espnet/conf/c2dst_lmft.yaml (the released weights).
LMFT_CONFIG = {
    "frontend": "melspec_torch_fix",
    "frontend_conf": {
        "preemp": True, "n_fft": 512, "log": True, "win_length": 400,
        "hop_length": 160, "f_min": 20, "f_max": 7600, "n_mels": 80,
        "normalize": "mvn",
    },
    "encoder": "redimnat1_encoder",
    "encoder_conf": {
        "stem_size": 32, "stem_kernel_size": [3, 2], "stem_stride": [1, 2],
        "stem_padding": [1, 0], "stage_config": "s5_d2-2_s_16l_k7_div24_div48_g1",
        "na_type_2d": "nattn2d_decay_rpb_v1", "ga_type_2d": "axial_static_v1",
        "ffn_2d_type": "swiglu", "redim_mult": 4, "ls_init_2d": 1.0e-5,
        "redim_stem_norm_in_type": "bn", "redim_proj_norm_in_type": "bn",
        "redim_proj_norm_out_type": "bn", "redim_fin_norm_type": "bn",
        "redim_block_norm_type": "ln", "redim_aggregation_type": "ws2d",
        "redim_post_post_norm": False, "output_size_1d": 144, "nattn_heads_1d": 9,
        "gattn_heads_1d": 3, "linear_units_1d": 576, "kernel_size_1d": 31,
        "num_blocks_1d": 8, "gattn_freq_1d": 4, "mfa_freq": 1,
        "nattn_type_1d": "nattn1d_decay_rpb_v1", "gattn_type_1d": "gattn1d_static_v1",
        "norm_1d_type": "ln", "ffn_1d_type": "swiglu", "ls_init_1d": 1.0e-5,
        "fin_norm_1d_type": "identity", "drop_path_rate": 0.1,
        "drop_path_policy": "linear", "activation_type": "swish", "init_style": "v5",
        "mfa": True, "extra_type": "ntk", "extra_len": 300,
    },
    "pooling": "chn_attn_stat_legacy",
    "pooling_conf": {},
    "projector": "rawnet3",
    "projector_conf": {"output_size": 192},
    "loss": "sphereface2",
    "loss_conf": {"margin": 0.3, "scale": 32, "t": 3, "lambda_": 0.7, "jt": True},
    "spk_num": 5994,
}


# ESPnet's own chn_attn_stat is the paper's pooling only before this version
STOCK_POOLING_CHANGED = 202409


def espnet_version(cfg: dict):
    """YYYYMM of an ESPnet config's ``version`` (e.g. '202402', '202612.post1'), or None."""
    m = re.match(r"\s*(\d{6})", str(cfg.get("version", "")))
    return int(m.group(1)) if m else None


def check_pooling(cfg: dict) -> None:
    """``pooling: chn_attn_stat`` names the paper's pooling only in configs written by
    ESPnet before 202409 (the paper's configs say 202402); later ESPnet's
    chn_attn_stat is another function, which C2D-ST does not have.  Raises ValueError
    for chn_attn_stat with a later or missing ``version``."""
    name = str(cfg.get("pooling", "")).lower()
    if name != "chn_attn_stat":
        return
    ver = espnet_version(cfg)
    if ver is None or ver >= STOCK_POOLING_CHANGED:
        raise ValueError(
            f"pooling 'chn_attn_stat' with ESPnet version {cfg.get('version')!r}: it is the "
            f"paper's pooling only in configs of ESPnet before {STOCK_POOLING_CHANGED} "
            "(the paper's say 202402). For C2D-ST write pooling: chn_attn_stat_legacy.")


def get_class(kind: str, name: str):
    try:
        target = REGISTRY[kind][name.lower()]
    except KeyError:
        raise KeyError(f"unknown {kind} {name!r}; available: {sorted(REGISTRY[kind])}") from None
    mod, cls = target.split(":")
    return getattr(importlib.import_module(mod), cls)


def build_component(kind: str, name: str, conf: Optional[dict] = None, **kwargs):
    return get_class(kind, name)(**kwargs, **(conf or {}))


def _load_config(config) -> dict:
    if config is None:
        return copy.deepcopy(LMFT_CONFIG)
    if isinstance(config, dict):
        return config
    with open(config) as f:
        return yaml.safe_load(f)


def check_state_dict(state, path) -> None:
    """Raise ValueError when ``state``, loaded from ``path``, is not a flat dict of tensors."""
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor)
                                               for v in state.values()):
        keys = list(state)[:5] if isinstance(state, dict) else type(state).__name__
        raise ValueError(f"{path} is not a state_dict of tensors (top level: {keys}); "
                         "a training checkpoint holds the model's state_dict under a key")


class C2DST(nn.Module):
    """waveform -> speaker embedding (frontend, encoder, pooling, projector).

    ``loss`` holds the SphereFace2 head; it is only needed to train or fine-tune.
    """

    def __init__(self, frontend, encoder, pooling, projector, loss=None):
        super().__init__()
        self.frontend = frontend
        self.encoder = encoder
        self.pooling = pooling
        self.projector = projector
        self.loss = loss

    @classmethod
    def from_config(cls, config: Union[str, dict, None] = None, with_loss: bool = False):
        """Build from a config dict or YAML path (ESPnet exp config.yaml, or a
        recipe conf); ``None`` builds the released LMFT model."""
        cfg = _load_config(config)
        check_pooling(cfg)
        for key in ("specaug", "normalize"):
            if cfg.get(key) is not None:
                raise NotImplementedError(f"{key}={cfg[key]!r} is not part of C2D-ST")
        frontend = build_component("frontend", cfg["frontend"], cfg.get("frontend_conf"))
        encoder = build_component("encoder", cfg["encoder"], cfg.get("encoder_conf"),
                                  input_size=frontend.output_size())
        pooling = build_component("pooling", cfg["pooling"], cfg.get("pooling_conf"),
                                  input_size=encoder.output_size())
        projector = build_component("projector", cfg["projector"], cfg.get("projector_conf"),
                                    input_size=pooling.output_size())
        loss = None
        if with_loss:
            loss = build_component("loss", cfg["loss"], cfg.get("loss_conf"),
                                   nout=projector.output_size(), nclasses=cfg["spk_num"])
        return cls(frontend, encoder, pooling, projector, loss)

    @classmethod
    def from_pretrained(cls, ckpt_path, config: Union[str, dict, None] = None,
                        map_location="cpu", with_loss: Optional[bool] = None,
                        strict: bool = True):
        """Load weights saved from this model or from ESPnet (``*.pth``).

        ``config`` must be the config the weights were trained with (the ``config.yaml``
        next to an ESPnet checkpoint; ``None``: the released LMFT model).  Pretraining and
        LMFT weights have the same tensor names and shapes but another ``extra_len``
        (150 / 300), so a wrong pair loads without an error and gives other embeddings
        for long utterances.

        ``with_loss=None`` keeps the SphereFace2 head only if the file has one.
        When the config has no ``spk_num`` (a recipe conf; ``spk.sh`` passes it on
        the command line), the class count is taken from the head in the file
        (its rows, divided by 3 with ``jt``); ``with_loss=True`` raises ValueError when
        the file has no head either.
        """
        state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        check_state_dict(state, ckpt_path)
        if state and all(k.startswith("module.") for k in state):
            raise ValueError(f"the keys of {ckpt_path} start with 'module.' (saved from a "
                             "DistributedDataParallel model); remove that prefix")
        has_loss = any(k.startswith("loss.") for k in state)
        if with_loss is None:
            with_loss = has_loss
        if not with_loss:
            state = {k: v for k, v in state.items() if not k.startswith("loss.")}
        cfg = _load_config(config)
        if with_loss and cfg.get("spk_num") is None:
            if "loss.weight" not in state:
                raise ValueError(f"the config has no spk_num and {ckpt_path} has no head "
                                 "(loss.weight) to take the class count from; give spk_num in "
                                 "the config, or with_loss=False for a model without the head")
            rows = state["loss.weight"].size(0)
            jt = bool((cfg.get("loss_conf") or {}).get("jt", False))
            if jt and rows % 3:
                raise ValueError(f"loss.weight has {rows} rows, not a multiple of 3 (jt)")
            cfg = dict(cfg, spk_num=rows // 3 if jt else rows)
        model = cls.from_config(cfg, with_loss=with_loss)
        model.load_state_dict(state, strict=strict)
        return model

    def embedding_size(self) -> int:
        return self.projector.output_size()

    def forward(self, speech: torch.Tensor) -> torch.Tensor:
        """speech: (B, samples) 16 kHz waveform(s) of equal length -> (B, 192).

        Statistics pooling runs over all frames, so batch only equal-length
        inputs (the paper extracts one full-length utterance per forward pass).
        Inputs shorter than ``MIN_SAMPLES`` (480 samples, 0.03 s) raise ValueError.
        """
        if speech.size(-1) < MIN_SAMPLES:
            raise ValueError(
                f"input of {speech.size(-1)} samples is too short: C2D-ST needs at least "
                f"{MIN_SAMPLES} samples ({MIN_SAMPLES / 16000:g} s at 16 kHz)")
        feats, _ = self.frontend(speech)
        return self.projector(self.pooling(self.encoder(feats)))


def load_model(ckpt_path, config=None, device="cpu") -> C2DST:
    """Released LMFT weights (or any compatible checkpoint) -> eval-mode model."""
    return C2DST.from_pretrained(ckpt_path, config, with_loss=False).to(device).eval()
