"""wespeaker/bin/extract.py with C2D-ST registered (same arguments).  load_checkpoint is
replaced in wespeaker.bin.extract: --model_path must have every tensor of a C2D-ST model."""
import fire

import wespeaker.bin.extract as _extract

from c2dst.wespeaker import register
from c2dst.wespeaker.checkpoint import checked


def patch():
    register()
    if not getattr(_extract, "_c2dst_patched", False):
        _extract.load_checkpoint = checked(_extract.load_checkpoint)
        _extract._c2dst_patched = True


if __name__ == "__main__":
    patch()
    fire.Fire(_extract.extract)
