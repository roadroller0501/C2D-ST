"""Kaldi ark of embeddings (WeSpeaker extract.py output) -> .npz keyed by utterance id,
the format the scoring scripts in recipes/espnet/local/ read.

    python tools/ark_to_npz.py exp/C2DST/emb/test/xvector.ark test_embeddings.npz \
        --list lists/test.scp

With --list (an "id path" list, e.g. the wav.scp the extraction list was made from)
the keys must be exactly the ids of the list.  Needs kaldiio (installed with WeSpeaker).
"""
import argparse
import sys

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ark", help="xvector.ark written by wespeaker/bin/extract.py")
    p.add_argument("npz", help="output .npz (utterance id -> float32 embedding)")
    p.add_argument("--list", default=None,
                   help="id list (first column) the keys must match exactly")
    a = p.parse_args(argv)

    import kaldiio

    embd = {}
    for k, v in kaldiio.load_ark(a.ark):
        if k in embd:
            sys.exit(f"{a.ark}: utterance {k} appears twice")
        embd[k] = np.asarray(v, dtype=np.float32)
    if a.list:
        with open(a.list) as f:
            ids = [line.split(maxsplit=1)[0] for line in f if line.strip()]
        missing, extra = set(ids) - set(embd), set(embd) - set(ids)
        if missing or extra:
            sys.exit(f"{a.ark}: {len(missing)} ids of {a.list} missing "
                     f"(e.g. {sorted(missing)[:3]}), {len(extra)} not in the list "
                     f"(e.g. {sorted(extra)[:3]})")
    # np.savez adds the suffix itself; the message names the file it writes
    out = a.npz if a.npz.endswith(".npz") else a.npz + ".npz"
    np.savez(out, **embd)
    print(f"wrote {out}: {len(embd)} embeddings")


if __name__ == "__main__":
    main()
