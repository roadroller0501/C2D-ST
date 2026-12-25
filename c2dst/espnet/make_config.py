"""Write the ESPnet ``config.yaml`` that ``spk_train`` would write for a C2D-ST
recipe conf, so the released weights can be used for extraction without training.

    python -m c2dst.espnet.make_config --conf conf/c2dst/c2dst_lmft.yaml \
        --output exp/spk_c2dst_lmft_raw/config.yaml [--spk_num 5994]

The conf is parsed with ESPnet's ``SpeakerTask`` parser (C2D-ST registered
first), so every key not in the conf gets ESPnet's default, as in a config.yaml
written by ``spk_train``; ``spk_num`` is the number of training speakers that
``spk.sh`` passes (5994 for the released LMFT model).  ``init_param`` is
cleared (the LMFT conf points it at the pretraining run).  ``pooling:
chn_attn_stat`` is refused (``c2dst.model.check_pooling``: the file gets this
ESPnet's version, whose chn_attn_stat is not the paper's pooling; the recipe
confs say chn_attn_stat_legacy).  The model is built from the result before it
is written.
"""
import argparse
import os

from c2dst.espnet import register
from c2dst.model import check_pooling


def make_config(conf: str, spk_num: int = 5994) -> dict:
    register()
    from espnet2 import __version__
    from espnet2.tasks.spk import SpeakerTask

    if spk_num < 1:
        raise ValueError(f"spk_num must be positive, got {spk_num}")
    args = SpeakerTask.get_parser().parse_args(["--config", conf])
    args.spk_num = int(spk_num)
    args.version = __version__
    args.init_param = []  # the conf's init_param (the pretraining run) is for training only
    check_pooling(vars(args))  # chn_attn_stat with this ESPnet's version: not the paper's
    SpeakerTask.build_model(args)  # fails here, not at extraction, if the conf is wrong
    return vars(args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--conf", default="conf/c2dst/c2dst_lmft.yaml",
                   help="recipe conf (recipes/espnet/conf/c2dst_lmft.yaml, copied to "
                        "conf/c2dst/ in egs2/voxceleb/spk1)")
    p.add_argument("--spk_num", type=int, default=5994,
                   help="number of training speakers (5994: VoxCeleb2 dev, LMFT)")
    p.add_argument("--output", required=True, help="config.yaml to write")
    a = p.parse_args(argv)

    from espnet2.utils.yaml_no_alias_safe_dump import yaml_no_alias_safe_dump

    cfg = make_config(a.conf, a.spk_num)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as f:
        yaml_no_alias_safe_dump(cfg, f, indent=4, sort_keys=False)
    print(f"wrote {a.output} ({len(cfg)} keys, spk_num {a.spk_num})")


if __name__ == "__main__":
    main()
