"""Convert C2D-ST weights from ESPnet (or the release file) to a WeSpeaker checkpoint.

    python -m c2dst.wespeaker.convert_espnet \
        --checkpoint exp/<espnet_exp>/latest.pth \
        --config recipes/wespeaker/conf/c2dst_infer.yaml \
        --output exp/c2dst_lmft/models/avg_model.pt [--num_class 5994]

Without ``--num_class`` the SphereFace2 head (``loss.*``) is dropped: the
result is for extraction.  With ``--num_class N`` the head is kept as
``projection.*`` with the first N rows of its weight (an LMFT ``jt`` head or a
speed-perturbed head with N = 5994 -> the speakers at speed 1.0); N must be
between 1 and the number of rows in the file.  The result is loaded strictly
into the model built from the WeSpeaker config (with an N-class projection when
N is given) before it is saved (WeSpeaker's own loader is non-strict and would
hide a mismatch).
"""
import argparse
import os

import torch
import yaml


def convert_state_dict(state: dict, num_class: int = None) -> dict:
    """ESPnet keys -> WeSpeaker keys.  ``num_class=None`` drops the head;
    otherwise ``loss.*`` -> ``projection.*`` with the first num_class rows."""
    if num_class is not None:
        if "loss.weight" not in state:
            raise ValueError("--num_class given, but the checkpoint has no loss.weight "
                             "(SphereFace2 head)")
        rows = state["loss.weight"].size(0)
        if not 1 <= num_class <= rows:
            raise ValueError(f"--num_class must be in [1, {rows}] (rows of loss.weight), "
                             f"got {num_class}")
    out = {}
    for k, v in state.items():
        if k.startswith("loss."):
            if num_class is None:
                continue
            k = "projection." + k[len("loss."):]
            if k == "projection.weight":
                v = v[:num_class].clone()
        out[k] = v
    return out


def build_wespeaker_model(wcfg: dict, num_class: int = None):
    """Build the model as wespeaker/bin/train.py does (projection only if num_class)."""
    from c2dst.wespeaker import register

    register()
    from wespeaker.frontend import frontend_class_dict
    from wespeaker.models import projections, speaker_model

    ds = wcfg["dataset_args"]
    frontend = frontend_class_dict[ds["frontend"]](
        **ds[ds["frontend"] + "_args"], sample_rate=ds["resample_rate"])
    margs = dict(wcfg["model_args"], feat_dim=frontend.output_size())
    model = speaker_model.get_speaker_model(wcfg["model"])(**margs)
    model.add_module("frontend", frontend)
    if num_class is not None:
        pargs = dict(wcfg["projection_args"], embed_dim=margs["embed_dim"],
                     num_class=num_class)
        model.add_module("projection", projections.get_projection(pargs))
    return model


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True, help="ESPnet *.pth or release .pth")
    p.add_argument("--config", required=True, help="WeSpeaker config (recipes/wespeaker/conf)")
    p.add_argument("--output", required=True, help="WeSpeaker checkpoint to write")
    p.add_argument("--num_class", type=int, default=None,
                   help="keep the SphereFace2 head with its first num_class rows "
                        "(default: drop the head)")
    a = p.parse_args(argv)

    with open(a.config) as f:
        wcfg = yaml.safe_load(f)
    state = convert_state_dict(
        torch.load(a.checkpoint, map_location="cpu", weights_only=True), a.num_class)
    rows = a.num_class
    model = build_wespeaker_model(wcfg, num_class=rows)
    model.load_state_dict(state, strict=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    torch.save(state, a.output)
    n = sum(v.numel() for k, v in state.items() if not k.startswith("projection."))
    print(f"wrote {a.output}: {len(state)} tensors, {n:,} values without projection, "
          f"projection rows: {rows}; strict load OK")


if __name__ == "__main__":
    main()
