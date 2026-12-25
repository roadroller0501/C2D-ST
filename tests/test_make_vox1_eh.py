"""recipes/espnet/local/make_vox1_eh.sh on a fake VoxCeleb1 data dir (CPU, no download:
the trial lists come through --lists_dir or a stand-in for wget).  Stand-ins replace ESPnet's
utils/parse_options.sh, utils/utt2spk_to_spk2utt.pl and local/convert_trial.py."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

PARSE_OPTIONS = r'''while [ $# -gt 0 ]; do
    case "$1" in
        --*) name=${1#--}; name=${name//-/_}; eval "${name}=\"\$2\""; shift 2 ;;
        *) break ;;
    esac
done
'''
UTT2SPK_TO_SPK2UTT = r'''#!/usr/bin/env python3
import sys
spk = {}
for line in open(sys.argv[1]):
    u, s = line.split()
    spk.setdefault(s, []).append(u)
for s in sorted(spk):
    print(s, " ".join(spk[s]))
'''
# same logic as ESPnet egs2/voxceleb/spk1/local/convert_trial.py
CONVERT_TRIAL = r'''import argparse, os
p = argparse.ArgumentParser()
p.add_argument("--trial"); p.add_argument("--scp"); p.add_argument("--out")
a = p.parse_args()
scp = dict(l.strip().split(" ") for l in open(a.scp))
with open(os.path.join(a.out, "trial.scp"), "w") as f1, \
        open(os.path.join(a.out, "trial2.scp"), "w") as f2, \
        open(os.path.join(a.out, "trial_label"), "w") as fl:
    for tr in open(a.trial):
        label, u1, u2 = tr.strip().split(" ")
        u1, u2 = u1[:-4], u2[:-4]
        key = f"{u1}*{u2}"
        f1.write(f"{key} {scp[u1]}\n"); f2.write(f"{key} {scp[u2]}\n"); fl.write(f"{key} {label}\n")
'''


def _write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def test_make_vox1_eh(tmp_path):
    e = tmp_path / "spk1"
    _write(str(e / "utils/parse_options.sh"), PARSE_OPTIONS)
    _write(str(e / "utils/utt2spk_to_spk2utt.pl"), UTT2SPK_TO_SPK2UTT, 0o755)
    _write(str(e / "local/convert_trial.py"), CONVERT_TRIAL)
    shutil.copy(os.path.join(ROOT, "recipes/espnet/local/make_vox1_eh.sh"),
                e / "local/make_vox1_eh.sh")
    src = {}
    for part, spks in (("dev", ("id10001", "id10002", "id10003")), ("test", ("id10270",))):
        lines = {f"{s}/v{i}/0000{j}": f"/db/{part}/{s}/v{i}/0000{j}.wav"
                 for s in spks for i in range(2) for j in range(1, 3)}
        src.update(lines)
        d = e / f"data/voxceleb1_{part}"
        _write(str(d / "wav.scp"), "".join(f"{u} {p}\n" for u, p in sorted(lines.items())))
        _write(str(d / "utt2spk"), "".join(f"{u} {u.split('/')[0]}\n" for u in sorted(lines)))
    lists = tmp_path / "lists"
    _write(str(lists / "list_test_all2.txt"),
           "1 id10001/v0/00001.wav id10001/v1/00002.wav\n"
           "0 id10001/v0/00001.wav id10270/v0/00001.wav\n"
           "0 id10002/v1/00001.wav id10003/v0/00002.wav\n")
    _write(str(lists / "list_test_hard2.txt"),
           "1 id10003/v0/00001.wav id10003/v1/00001.wav\n")
    r = subprocess.run(["bash", "local/make_vox1_eh.sh", "--lists_dir", str(lists),
                        "--num_trials_e", "3", "--num_trials_h", "1"], cwd=e,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr

    want = {"e": {"id10001/v0/00001", "id10001/v1/00002", "id10270/v0/00001",
                  "id10002/v1/00001", "id10003/v0/00002"},
            "h": {"id10003/v0/00001", "id10003/v1/00001"}}
    for x, utts in want.items():
        d = e / f"data/voxceleb1_test_{x}"
        wav = dict(line.split() for line in open(d / "wav.scp"))
        assert set(wav) == utts and all(wav[u] == src[u] for u in utts)
        u2s = dict(line.split() for line in open(d / "utt2spk"))
        assert set(u2s) == utts and all(u2s[u] == u.split("/")[0] for u in utts)
        s2u = {line.split()[0]: set(line.split()[1:]) for line in open(d / "spk2utt")}
        assert set().union(*s2u.values()) == utts
        labels = open(d / "trial_label").read().split("\n")[:-1]
        assert len(labels) == (3 if x == "e" else 1)
        for f in ("trial.scp", "trial2.scp"):
            assert len(open(d / f).readlines()) == len(labels)
        assert not [p for p in os.listdir(d) if p.endswith(".all") or p == "trial_utts"]



def test_many_ids_in_dev_and_test_stop_with_message(tmp_path):
    """More duplicates than a pipe holds: the check must still print its message (with
    head -3 under pipefail, uniq got SIGPIPE and the script exited 141 silently)."""
    e = tmp_path / "spk1"
    _write(str(e / "utils/parse_options.sh"), PARSE_OPTIONS)
    _write(str(e / "utils/utt2spk_to_spk2utt.pl"), UTT2SPK_TO_SPK2UTT, 0o755)
    _write(str(e / "local/convert_trial.py"), CONVERT_TRIAL)
    shutil.copy(os.path.join(ROOT, "recipes/espnet/local/make_vox1_eh.sh"),
                e / "local/make_vox1_eh.sh")
    ids = [f"id{10000 + i // 100}/v{i % 10}/{i:05d}" for i in range(30000)]
    for part in ("dev", "test"):
        d = e / f"data/voxceleb1_{part}"
        _write(str(d / "wav.scp"), "".join(f"{u} /db/{part}/{u}.wav\n" for u in ids))
        _write(str(d / "utt2spk"), "".join(f"{u} {u.split('/')[0]}\n" for u in ids))
    lists = tmp_path / "lists"
    for name in ("list_test_all2.txt", "list_test_hard2.txt"):
        _write(str(lists / name), f"1 {ids[0]}.wav {ids[1]}.wav\n")
    r = subprocess.run(["bash", "local/make_vox1_eh.sh", "--lists_dir", str(lists),
                        "--num_trials_e", "1", "--num_trials_h", "1"], cwd=e,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert "utterance ids in both dev and test" in r.stderr


WGET = r'''#!/usr/bin/env bash
# wget -O <file> <url>: STUB_LINES trials, then exit code STUB_EXIT
for i in $(seq "${STUB_LINES}"); do echo "1 id1/v/1.wav id1/v/2.wav"; done > "$2"
exit "${STUB_EXIT}"
'''


def _small(tmp_path):
    e = tmp_path / "spk1"
    _write(str(e / "utils/parse_options.sh"), PARSE_OPTIONS)
    _write(str(e / "utils/utt2spk_to_spk2utt.pl"), UTT2SPK_TO_SPK2UTT, 0o755)
    _write(str(e / "local/convert_trial.py"), CONVERT_TRIAL)
    shutil.copy(os.path.join(ROOT, "recipes/espnet/local/make_vox1_eh.sh"),
                e / "local/make_vox1_eh.sh")
    for part, utts in (("dev", ("id1/v/1", "id1/v/2")), ("test", ("id2/v/1",))):
        d = e / f"data/voxceleb1_{part}"
        _write(str(d / "wav.scp"), "".join(f"{u} /db/{u}.wav\n" for u in utts))
        _write(str(d / "utt2spk"), "".join(f"{u} {u[:3]}\n" for u in utts))
    _write(str(tmp_path / "bin/wget"), WGET, 0o755)
    return e


def _download(tmp_path, e, lines, code, *args):
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
               STUB_LINES=str(lines), STUB_EXIT=str(code))
    return subprocess.run(["bash", "local/make_vox1_eh.sh", "--lists_dir",
                           str(tmp_path / "lists"), *args], cwd=e, env=env, capture_output=True,
                          text=True, timeout=60)


def test_interrupted_download_is_not_used(tmp_path):
    e = _small(tmp_path)
    num = ("--num_trials_e", "4", "--num_trials_h", "4")
    for lines, code in ((2, 4), (2, 0)):  # wget fails; wget returns 0 with half the list
        r = _download(tmp_path, e, lines, code, *num)
        assert r.returncode != 0
        assert not (tmp_path / "lists/list_test_all2.txt").exists()
        assert not (e / "data/voxceleb1_test_e").exists()
    assert "has 2 trials, expected 4" in r.stderr
    r = _download(tmp_path, e, 4, 0, *num)  # the next run downloads it again
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "lists/list_test_all2.txt").read_text().count("\n") == 4


def test_official_trial_counts_by_default(tmp_path):
    e = _small(tmp_path)
    for name, n in (("list_test_all2.txt", 579818), ("list_test_hard2.txt", 550893)):
        _write(str(tmp_path / "lists" / name), "1 id1/v/1.wav id1/v/2.wav\n" * n)
    r = _download(tmp_path, e, 0, 0)
    assert r.returncode == 1
    assert "list_test_hard2.txt has 550893 trials, expected 550894" in r.stderr
    assert not (e / "data/voxceleb1_test_e").exists()  # both lists are checked first


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
