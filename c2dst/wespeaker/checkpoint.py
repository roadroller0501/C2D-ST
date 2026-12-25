"""Check of the weights that the WeSpeaker launchers load.

WeSpeaker's ``load_checkpoint`` is non-strict: tensors that the file lacks keep their
initial values, with a warning in the log, or without one for ``projection.*``.
"""
import functools

import torch

from c2dst.model import check_state_dict


def _some(keys):
    return ", ".join(keys[:3]) + (", ..." if len(keys) > 3 else "")


def check_weights(model, path) -> None:
    """Raise ValueError unless the file has every tensor of ``model`` and no others than a
    head (``projection.*``, or ``loss.*`` in ESPnet files) that ``model`` does not have."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]  # as load_checkpoint does
    check_state_dict(state, path)
    keys = list(model.state_dict())
    missing = [k for k in keys if k not in state]
    if missing:
        if state and all(k.startswith("module.") for k in state):
            fix = ("its keys start with 'module.' (saved from a DistributedDataParallel "
                   "model); remove that prefix")
        elif all(k.startswith("projection.") for k in missing):
            fix = ("--checkpoint needs the SphereFace2 head too. For an ESPnet file with the "
                   "head (loss.*) run c2dst.wespeaker.convert_espnet with --num_class; to train "
                   "a new head on these weights use --model_init instead of --checkpoint, with a "
                   "new --exp_dir (without --checkpoint WeSpeaker refuses one that has models/)")
        else:
            fix = "use weights of the model in the config"
        raise ValueError(f"{path} lacks {len(missing)} of the {len(keys)} tensors of the model "
                         f"({_some(missing)}): {fix}")
    known = set(keys)
    extra = [k for k in state
             if k not in known and not k.startswith(("projection.", "loss."))]
    if extra:
        raise ValueError(f"{path} has {len(extra)} tensors that the model lacks "
                         f"({_some(extra)}): use the config the weights were trained with")


def checked(load_checkpoint):
    """``load_checkpoint(model, path)`` that calls check_weights first for a C2D-ST model."""
    @functools.wraps(load_checkpoint)
    def wrapped(model, path):
        from c2dst.wespeaker import C2DSTSpeakerModel

        if isinstance(model, C2DSTSpeakerModel):
            check_weights(model, path)
        return load_checkpoint(model, path)
    return wrapped
