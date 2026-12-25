"""recipes/espnet/local/paper_lists.py: strip and rebuild round trip, refusals (CPU)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "recipes", "espnet", "local", "paper_lists.py")


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT, *map(str, args)], capture_output=True,
                          text=True)


def _full_set(d, root="/srv/vox2"):
    """A list set as the generators write it."""
    d.mkdir(parents=True, exist_ok=True)
    w = lambda u: f"{root}/{u}.flac"  # noqa: E731
    coh = ["a/x/1", "b/y/2"]
    trials = [("a/x/1", "a/x/3", 1), ("c/z/4", "a/x/1", 0)]
    utts = ["a/x/1", "a/x/3", "c/z/4"]
    (d / "cohort.scp").write_text("".join(f"{u} {w(u)}\n" for u in coh))
    (d / "cohort_speech_shape").write_text("".join(f"{u} 1600{i}\n" for i, u in enumerate(coh)))
    (d / "cohort2.scp").write_text("")
    (d / "cohort_label").write_text("")
    (d / "qmf_train.scp").write_text("".join(f"{a}*{b} {w(a)}\n" for a, b, _ in trials))
    (d / "qmf_train2.scp").write_text("".join(f"{a}*{b} {w(b)}\n" for a, b, _ in trials))
    (d / "qmf_train_label").write_text("".join(f"{a}*{b} {lab}\n" for a, b, lab in trials))
    (d / "qmf_train_wav.scp").write_text("".join(f"{u} {w(u)}\n" for u in utts))
    (d / "qmf_train_speech_shape").write_text("".join(f"{u} 3200{i}\n" for i, u in enumerate(utts)))
    wav = d.parent / f"wav_{d.name}.scp"
    wav.write_text("".join(f"{u} {w(u)}\n" for u in sorted(set(coh + utts)) + ["d/q/5"]))
    return wav


def test_strip_then_rebuild_elsewhere(tmp_path):
    _full_set(tmp_path / "orig")
    r = _run("strip", tmp_path / "orig", tmp_path / "ids")
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(tmp_path / "ids")) == ["cohort_speech_shape", "qmf_train_label",
                                                    "qmf_train_speech_shape"]
    assert len(r.stdout.split("\n")) == 4  # three sha256 lines
    for f in os.listdir(tmp_path / "ids"):
        assert "/srv/" not in (tmp_path / "ids" / f).read_text()
    wav = _full_set(tmp_path / "other", root="/home/me/data")
    r = _run("rebuild", tmp_path / "ids", wav, tmp_path / "back")
    assert r.returncode == 0, r.stderr
    for f in os.listdir(tmp_path / "other"):
        assert (tmp_path / "back" / f).read_text() == (tmp_path / "other" / f).read_text(), f


def test_rebuild_only_and_missing_id(tmp_path):
    _full_set(tmp_path / "orig")
    assert _run("strip", tmp_path / "orig", tmp_path / "ids").returncode == 0
    wav = tmp_path / "wav.scp"
    wav.write_text("a/x/1 /p/1.flac\nb/y/2 /p/2.flac\n")  # QMF utterances missing
    r = _run("rebuild", "--only", "cohort", tmp_path / "ids", wav, tmp_path / "coh")
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(tmp_path / "coh")) == ["cohort.scp", "cohort2.scp", "cohort_label",
                                                    "cohort_speech_shape"]
    r = _run("rebuild", tmp_path / "ids", wav, tmp_path / "all")
    assert r.returncode == 1
    assert "2 utterance ids of" in r.stderr and "a/x/3" in r.stderr
    assert not os.path.exists(tmp_path / "all")
    before = (tmp_path / "coh" / "cohort.scp").read_text()
    wav.write_text("a/x/1 /q/1.flac\nb/y/2 /q/2.flac\n")
    r = _run("rebuild", "--only", "cohort", tmp_path / "ids", wav, tmp_path / "coh")
    assert r.returncode == 1 and "nothing is overwritten" in r.stderr
    assert (tmp_path / "coh" / "cohort.scp").read_text() == before


@pytest.mark.parametrize("break_it", ["path", "order"])
def test_strip_refuses_sets_rebuild_cannot_give_back(tmp_path, break_it):
    d = tmp_path / "orig"
    _full_set(d)
    if break_it == "path":  # qmf_train2.scp not the path of the second utterance
        (d / "qmf_train2.scp").write_text("a/x/1*a/x/3 /srv/vox2/a/x/1.flac\n"
                                          "c/z/4*a/x/1 /srv/vox2/a/x/1.flac\n")
    else:  # qmf_train_wav.scp in another order than the trials
        (d / "qmf_train_speech_shape").write_text("a/x/3 1\na/x/1 2\nc/z/4 3\n")
    r = _run("strip", d, tmp_path / "ids")
    assert r.returncode == 1
    assert not os.path.exists(tmp_path / "ids" / "qmf_train_label")


def test_strip_does_not_overwrite(tmp_path):
    _full_set(tmp_path / "orig")
    (tmp_path / "ids").mkdir()
    (tmp_path / "ids" / "qmf_train_label").write_text("mine\n")
    r = _run("strip", tmp_path / "orig", tmp_path / "ids")
    assert r.returncode == 1 and "not overwritten" in r.stderr
    assert (tmp_path / "ids" / "qmf_train_label").read_text() == "mine\n"
