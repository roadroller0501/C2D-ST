"""The paper's cohort and QMF lists without file paths, and back.

The lists of the paper's run (written by generate_cohort_list.py and the paper's run of
generate_qmf_train_list.py) hold the paths of the machine they were made on.  Three files
without paths are enough to rebuild them on another machine:

    cohort_speech_shape      <utt id> <samples>       cohort utterances, in list order
    qmf_train_speech_shape   <utt id> <samples>       QMF utterances, in list order
    qmf_train_label          <utt1>*<utt2> <0|1>      QMF trials, in list order

    python paper_lists.py strip <list dir> <out dir>
        check that the full set in <list dir> is what rebuild writes back, then write the
        three files to <out dir> (which must not hold them yet) and print their SHA-256
    python paper_lists.py rebuild [--only cohort|qmf] <id dir> <wav.scp> <out dir>
        write the full set (cohort.scp, cohort2.scp, cohort_label, cohort_speech_shape;
        qmf_train.scp, qmf_train2.scp, qmf_train_label, qmf_train_wav.scp,
        qmf_train_speech_shape) with the paths of <wav.scp>.  Stops before writing
        anything if an utterance id is not in <wav.scp> or a file to write exists.

The speech_shape files keep the paper's sample counts; the scoring does not read them
(extraction and QMF read the audio).
"""
import argparse
import hashlib
import os
import sys

ID_FILES = ("cohort_speech_shape", "qmf_train_speech_shape", "qmf_train_label")
COHORT_FILES = ("cohort.scp", "cohort2.scp", "cohort_label", "cohort_speech_shape")
QMF_FILES = ("qmf_train.scp", "qmf_train2.scp", "qmf_train_label", "qmf_train_wav.scp",
             "qmf_train_speech_shape")


def _pairs(path):
    """Lines of ``path`` as (key, rest) split at the first space."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            key, sep, rest = line.partition(" ")
            if not sep or not key or not rest:
                sys.exit(f"{path}:{n}: expected '<key> <value>', got {line!r}")
            out.append((key, rest))
    return out


def _read_ids(id_dir, only):
    """The three ID files, checked: integer lengths, 0/1 labels, trials made of utterances
    of qmf_train_speech_shape."""
    got = {}
    for name in ID_FILES:
        if only == "cohort" and name != "cohort_speech_shape":
            continue
        if only == "qmf" and name == "cohort_speech_shape":
            continue
        path = os.path.join(id_dir, name)
        if not os.path.isfile(path):
            sys.exit(f"{path} not found")
        rows = _pairs(path)
        if not rows:
            sys.exit(f"{path} is empty")
        for key, val in rows:
            ok = val in ("0", "1") if name == "qmf_train_label" else val.isdigit()
            if not ok or " " in val:
                sys.exit(f"{path}: bad value {val!r} for {key}")
        keys = [k for k, _ in rows]
        if len(set(keys)) != len(keys):
            sys.exit(f"{path}: duplicate keys")
        got[name] = rows
    if "qmf_train_label" in got:
        utts = [k for k, _ in got["qmf_train_speech_shape"]]
        order, seen = [], set()
        for key, _ in got["qmf_train_label"]:
            parts = key.split("*")
            if len(parts) != 2 or not all(parts):
                sys.exit(f"qmf_train_label: bad trial key {key!r}")
            for u in parts:
                if u not in seen:
                    seen.add(u)
                    order.append(u)
        if order != utts:
            sys.exit("qmf_train_speech_shape does not list the utterances of qmf_train_label "
                     "in order of first appearance")
    return got


def _write(out_dir, name, lines):
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        f.writelines(lines)


def rebuild(id_dir, wav_scp, out_dir, only=None):
    ids = _read_ids(id_dir, only)
    wav = dict(_pairs(wav_scp))
    for name, rows in ids.items():
        utts = [u for key, _ in rows for u in key.split("*")]
        missing = sorted({u for u in utts if u not in wav})
        if missing:
            sys.exit(f"{len(missing)} utterance ids of {os.path.join(id_dir, name)} are not in "
                     f"{wav_scp} (e.g. {', '.join(missing[:3])}); format VoxCeleb2 dev with "
                     "all its utterances")
    names = (COHORT_FILES if "cohort_speech_shape" in ids else ()) + \
        (QMF_FILES if "qmf_train_label" in ids else ())
    exist = [n for n in names if os.path.exists(os.path.join(out_dir, n))]
    if exist:
        sys.exit(f"{out_dir} already holds {', '.join(exist)}; nothing is overwritten")
    os.makedirs(out_dir, exist_ok=True)
    if "cohort_speech_shape" in ids:
        rows = ids["cohort_speech_shape"]
        _write(out_dir, "cohort.scp", [f"{u} {wav[u]}\n" for u, _ in rows])
        _write(out_dir, "cohort_speech_shape", [f"{u} {n}\n" for u, n in rows])
        _write(out_dir, "cohort2.scp", [])
        _write(out_dir, "cohort_label", [])
    if "qmf_train_label" in ids:
        trials = ids["qmf_train_label"]
        _write(out_dir, "qmf_train.scp", [f"{k} {wav[k.split('*')[0]]}\n" for k, _ in trials])
        _write(out_dir, "qmf_train2.scp", [f"{k} {wav[k.split('*')[1]]}\n" for k, _ in trials])
        _write(out_dir, "qmf_train_label", [f"{k} {lab}\n" for k, lab in trials])
        shape = ids["qmf_train_speech_shape"]
        _write(out_dir, "qmf_train_wav.scp", [f"{u} {wav[u]}\n" for u, _ in shape])
        _write(out_dir, "qmf_train_speech_shape", [f"{u} {n}\n" for u, n in shape])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def strip(list_dir, out_dir):
    """Write the ID files of a full list set, after checking that rebuild gives the set
    back (with the paths of its own cohort.scp / qmf_train_wav.scp)."""
    import tempfile

    for name in COHORT_FILES + QMF_FILES:
        if not os.path.isfile(os.path.join(list_dir, name)):
            sys.exit(f"{os.path.join(list_dir, name)} not found")
    for name in ID_FILES:
        if os.path.exists(os.path.join(out_dir, name)):
            sys.exit(f"{os.path.join(out_dir, name)} exists; not overwritten")
    with tempfile.TemporaryDirectory() as tmp:
        ids, back = os.path.join(tmp, "ids"), os.path.join(tmp, "back")
        os.makedirs(ids)
        for name in ID_FILES:
            with open(os.path.join(list_dir, name), "rb") as f:
                data = f.read()
            with open(os.path.join(ids, name), "wb") as f:
                f.write(data)
        wav = os.path.join(tmp, "wav.scp")
        with open(wav, "w", encoding="utf-8") as f:
            for name in ("cohort.scp", "qmf_train_wav.scp"):
                f.writelines(f"{u} {p}\n" for u, p in _pairs(os.path.join(list_dir, name)))
        paths = {}  # an id can be in both lists; it must have one path
        for u, p in _pairs(wav):
            if paths.setdefault(u, p) != p:
                sys.exit(f"{u} has two paths in cohort.scp / qmf_train_wav.scp")
        rebuild(ids, wav, back)
        for name in COHORT_FILES + QMF_FILES:
            with open(os.path.join(list_dir, name), "rb") as a, \
                    open(os.path.join(back, name), "rb") as b:
                if a.read() != b.read():
                    sys.exit(f"{name}: the ID files do not rebuild {list_dir}/{name}; not stripped")
        os.makedirs(out_dir, exist_ok=True)
        for name in ID_FILES:
            with open(os.path.join(ids, name), "rb") as f:
                data = f.read()
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(data)
    for name in ID_FILES:
        print(f"{_sha256(os.path.join(out_dir, name))}  {name}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strip")
    s.add_argument("list_dir")
    s.add_argument("out_dir")
    r = sub.add_parser("rebuild")
    r.add_argument("--only", choices=("cohort", "qmf"))
    r.add_argument("id_dir")
    r.add_argument("wav_scp")
    r.add_argument("out_dir")
    a = p.parse_args(argv)
    if a.cmd == "strip":
        strip(a.list_dir, a.out_dir)
    else:
        rebuild(a.id_dir, a.wav_scp, a.out_dir, a.only)


if __name__ == "__main__":
    main()
