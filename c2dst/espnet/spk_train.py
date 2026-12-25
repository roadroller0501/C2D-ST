"""espnet2.bin.spk_train with the C2D-ST classes registered (same arguments).

    python -m c2dst.espnet.spk_train --config conf/c2dst/c2dst_pretrain.yaml ...

register() runs at import: with --ngpu N --multiprocessing_distributed true,
ESPnet spawns one process per GPU, and each re-imports this module (as
__mp_main__) before it builds the model.
"""
from c2dst.espnet import register

register()


def main(cmd=None):
    from espnet2.bin.spk_train import main as _main

    _main(cmd)


if __name__ == "__main__":
    main()
