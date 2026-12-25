"""ESPnet-style ``exclude_weight_decay`` for WeSpeaker.

WeSpeaker builds ``getattr(torch.optim, name)(model.parameters(), **args)``, so
the parameters carry their own group options (``p._optim``, as in ESPnet's
espnet2/optimizers/optim_groups.py) and C2DSTAdamW splits them into groups.
"""
import torch
import torch.nn as nn

_NORMS = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm, nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.LayerNorm,
    nn.LocalResponseNorm,
)


def mark_no_weight_decay(module: nn.Module):
    """ESPnet's rule with bias_weight_decay=False, normalization_weight_decay=False:
    no decay on biases, normalization layers, embeddings and parameters flagged
    ``_no_weight_decay`` (rpb, LayerScale, stage aggregation weights)."""
    black = (nn.Embedding,) + _NORMS
    for _, m in module.named_modules():
        for pn, p in m.named_parameters():
            if (pn.endswith("bias") or getattr(p, "_no_weight_decay", False)
                    or isinstance(m, black)):
                p._optim = {"weight_decay": 0.0}


class C2DSTAdamW(torch.optim.AdamW):
    def __init__(self, params, **conf):
        params = list(params)
        groups = [
            {"params": [p for p in params if not hasattr(p, "_optim")]},
            {"params": [p for p in params if hasattr(p, "_optim")], "weight_decay": 0.0},
        ]
        super().__init__([g for g in groups if g["params"]], **conf)
