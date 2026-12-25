"""Export an ESPnet C2D-ST checkpoint to the release weight files.

    python tools/export_weights.py --checkpoint exp/<lmft_exp>/2epoch.pth --out_dir weights/

writes
    c2dst_lmft.pth            encoder + frontend + pooling + projector (no loss.*), for inference
    c2dst_lmft_with_loss.pth  the same plus the SphereFace2 head (loss.*), to fine-tune further
Both are plain state_dicts.  Before anything is written, the model part of the
experiment's config.yaml (frontend, encoder incl. extra_len, pooling, projector,
loss incl. margin / jt, spk_num) must equal the released LMFT model
(c2dst.model.LMFT_CONFIG; a pretraining checkpoint has the same tensor shapes
with jt, so the shapes alone do not tell them apart), and both state dicts must
load strictly into it.  The config is <checkpoint dir>/config.yaml unless --config
names another file; one outside the checkpoint's directory (symbolic links resolved,
the default config.yaml included) is refused unless --allow_config_elsewhere is given.  Pooling ``chn_attn_stat`` is accepted only from
ESPnet versions before 202409 (whose chn_attn_stat is the paper's pooling);
later configs must say ``chn_attn_stat_legacy``.

--out_dir must not exist yet, not even as an empty directory or a link (nothing is
overwritten): both files are written into a temporary directory next to it, which is
renamed into place at the end and removed on any failure.  The new directory gets the
permissions of the umask.  SHA-256 sums are printed.
"""
import argparse
import hashlib
import os
import shutil
import stat
import sys
import tempfile

import torch
import yaml

from c2dst.model import LMFT_CONFIG, C2DST, check_pooling, check_state_dict

MODEL_KEYS = ("frontend", "frontend_conf", "encoder", "encoder_conf", "pooling",
              "pooling_conf", "projector", "projector_conf", "loss", "loss_conf", "spk_num")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_ABSENT = object()  # a key that is not there (None is a value)


def _show(value):
    return "not set" if value is _ABSENT else repr(value)


def config_mismatch(cfg: dict) -> list:
    """Model keys of an ESPnet config.yaml that differ from LMFT_CONFIG.  In the *_conf
    sections a key that LMFT_CONFIG does not have counts as a difference whatever its
    value, null included."""
    out = []
    for key in MODEL_KEYS:
        want, got = LMFT_CONFIG[key], cfg.get(key)
        if key == "pooling" and isinstance(got, str) and got.lower() == "chn_attn_stat":
            try:
                check_pooling(cfg)  # the paper's pooling in configs of ESPnet < 202409
                same = True
            except ValueError as e:
                out.append(f"pooling: {e}")
                continue
        elif key.endswith("_conf"):
            same = (got or {}) == want
        else:
            same = got == want
        if not same and key.endswith("_conf") and isinstance(got, dict):
            for sub in sorted(set(want) | set(got)):
                g, w = got.get(sub, _ABSENT), want.get(sub, _ABSENT)
                if g != w:
                    out.append(f"{key}.{sub}: {_show(g)} (released: {_show(w)})")
        elif not same:
            out.append(f"{key}: {got!r} (released: {want!r})")
    for key in ("specaug", "normalize"):
        if cfg.get(key) is not None:
            out.append(f"{key}: {cfg[key]!r} (released: None)")
    return out


def file_name(value: str) -> str:
    """--name: one file name, so that both files stay inside --out_dir."""
    if value in ("", ".", "..") or "/" in value or os.sep in value or "\0" in value:
        raise argparse.ArgumentTypeError(f"{value!r} is not a plain file name")
    return value


def refuse_existing(out_dir):
    if os.path.lexists(out_dir):  # a broken link too
        raise SystemExit(f"{out_dir} already exists; nothing is overwritten. Give an --out_dir "
                         "that does not exist yet")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True,
                   help="epoch file of the ESPnet LMFT run (e.g. 2epoch.pth or latest.pth, "
                        "not checkpoint.pth)")
    p.add_argument("--config", default=None,
                   help="config.yaml of the same ESPnet experiment "
                        "(default: <checkpoint dir>/config.yaml)")
    p.add_argument("--allow_config_elsewhere", action="store_true",
                   help="accept a config outside the checkpoint's directory")
    p.add_argument("--out_dir", required=True, help="directory to create; must not exist yet")
    p.add_argument("--name", default="c2dst_lmft", type=file_name,
                   help="file name without .pth (no directory)")
    a = p.parse_args(argv)

    ckpt_dir = os.path.dirname(os.path.realpath(a.checkpoint))
    if a.config is None:
        a.config = os.path.join(ckpt_dir, "config.yaml")
    if os.path.dirname(os.path.realpath(a.config)) != ckpt_dir:
        if not a.allow_config_elsewhere:
            raise SystemExit(f"{a.config} is not in the checkpoint's directory {ckpt_dir}; "
                             "pass --allow_config_elsewhere if it describes the same run")
        print(f"WARNING: config {a.config} is not in {ckpt_dir}; make sure it is the "
              "config of the run that wrote the checkpoint", file=sys.stderr)
    names = [f"{a.name}{suffix}.pth" for suffix in ("", "_with_loss")]
    out_dir = os.path.abspath(a.out_dir)
    refuse_existing(out_dir)

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    diff = config_mismatch(cfg)
    if diff:
        raise SystemExit(f"{a.config} is not the released LMFT model; nothing written:\n  "
                         + "\n  ".join(diff))
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    try:
        check_state_dict(state, a.checkpoint)
    except ValueError as e:
        raise SystemExit(f"{e}. Give an epoch file of the run, such as 2epoch.pth or "
                         "latest.pth, not checkpoint.pth; nothing written") from None
    state = {k: v.contiguous() for k, v in state.items()}
    model_only = {k: v for k, v in state.items() if not k.startswith("loss.")}
    files = (("", model_only, False), ("_with_loss", state, True))
    for _, sd, with_loss in files:  # validate both before writing anything
        C2DST.from_config(None, with_loss=with_loss).load_state_dict(sd, strict=True)
    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    umask = os.umask(0)
    os.umask(umask)
    mode = 0o777 & ~umask | os.stat(parent).st_mode & stat.S_ISGID  # as os.mkdir
    tmp = tempfile.mkdtemp(prefix=f".{os.path.basename(out_dir)}.tmp", dir=parent)  # 0700
    try:
        for name, (_, sd, _) in zip(names, files):
            torch.save(sd, os.path.join(tmp, name))
        os.chmod(tmp, mode)
        refuse_existing(out_dir)  # made since the check above: rename replaces an empty one
        os.rename(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for name, (_, sd, _) in zip(names, files):
        path = os.path.join(out_dir, name)
        n = sum(v.numel() for k, v in sd.items() if v.is_floating_point())
        print(f"{path}: {len(sd)} tensors, {n:,} float values, "
              f"{os.path.getsize(path) / 2**20:.1f} MiB, sha256 {sha256(path)}")


if __name__ == "__main__":
    main()
