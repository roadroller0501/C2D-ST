"""C2D-ST: Continuous 2D Spectral-Temporal Transformer for speaker verification.

    from c2dst import load_model
    model = load_model("c2dst_lmft.pth")          # eval mode, CPU
    emb = model(wav)                              # (1, samples) 16 kHz -> (1, 192)

Kept import-light (no torch at import time): ``c2dst._autoload`` is imported
from a .pth file in every Python process when the ESPnet hook is installed.
"""
__version__ = "1.0.0"

__all__ = ["C2DST", "load_model"]


def __getattr__(name):
    if name in __all__:
        from c2dst import model

        return getattr(model, name)
    raise AttributeError(name)
