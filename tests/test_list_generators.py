"""recipes/espnet/local/generate_{cohort_list,qmf_train_list}.py on a small synthetic
VoxCeleb2-dev dump (CPU): the outputs do not depend on PYTHONHASHSEED, and the QMF target
trials and utterance list do not depend on the order in which the utterances drawn for the
non-target trials are listed (the paper's run listed Python sets in hash-seed order)."""
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("yaml")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "recipes", "espnet", "local")
SR = 1000  # sf.info reads only the header; a low rate keeps the files small
SEEDS = ("1", "2", "3", "4242")
QMF_FILES = ("qmf_train.scp", "qmf_train2.scp", "qmf_train_label", "qmf_train_wav.scp",
             "qmf_train_speech_shape")
COHORT_FILES = ("cohort.scp", "cohort2.scp", "cohort_label", "cohort_speech_shape")


@pytest.fixture(scope="module")
def dump(tmp_path_factory):
    d = tmp_path_factory.mktemp("dump")
    rng = np.random.RandomState(1)
    wav, spk2utt = [], []
    for s in range(8):
        spk = f"id{s:05d}"
        utts = []
        for i in range(8):
            utt = f"{spk}/v{i % 3}x/{i:05d}"
            sec = (2.5, 3.0, 4.0, 5.5, 6.0, 7.0, 9.0, 1.5)[(i + s) % 8]  # short, long, < 2 s
            path = d / "wav" / f"{spk}_{i}.wav"
            path.parent.mkdir(exist_ok=True)
            sf.write(str(path), rng.randn(int(sec * SR)).astype("float32") * 0.01, SR)
            wav.append(f"{utt} {path}\n")
            utts.append(utt)
        spk2utt.append(f"{spk} {' '.join(utts)}\n")
    (d / "wav.scp").write_text("".join(wav))
    (d / "spk2utt").write_text("".join(spk2utt))
    (d / "utt2spk").write_text("".join(f"{u} {line.split()[0]}\n" for line in spk2utt
                                       for u in line.split()[1:]))
    (d / "cohort_label").write_text("")
    (d / "decode.yaml").write_text(
        "target_duration: -2560\nnum_cohort_spk: 8\nnum_utt_per_spk: 3\nutt_select_sec: 0\n"
        "qmf_dur_thresh: 6\nqmf_num_trial_per_condition: 40\n")
    return d


def _run(script, d, out, seed, source=None):
    out.mkdir()
    args = [str(d / "spk2utt"), str(d / "wav.scp"), str(out), str(d / "decode.yaml")]
    if "qmf" in script:
        args += [str(d / "utt2spk"), str(d / "cohort_label")]
    args.append("16k")
    if source is None:
        cmd = [sys.executable, os.path.join(LOCAL, script)]
    else:
        cmd = [sys.executable, "-c", source, script]
    r = subprocess.run(cmd + args, env=dict(os.environ, PYTHONHASHSEED=seed),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def _read(out, names):
    return {n: (out / n).read_text() for n in names}


def test_qmf_list_independent_of_hash_seed(dump, tmp_path):
    outs = [_read(_run("generate_qmf_train_list.py", dump, tmp_path / s, s), QMF_FILES)
            for s in SEEDS]
    assert outs[0]["qmf_train_label"].count(" 0\n") > 20  # non-target trials were drawn
    for o in outs[1:]:
        assert o == outs[0]


def test_cohort_list_independent_of_hash_seed(dump, tmp_path):
    outs = [_read(_run("generate_cohort_list.py", dump, tmp_path / s, s), COHORT_FILES)
            for s in SEEDS[:2]]
    assert outs[0]["cohort.scp"].count("\n") == 24
    assert outs[1] == outs[0]


def _targets(o):
    return [line for line in o["qmf_train_label"].splitlines() if line.endswith(" 1")]


def test_target_trials_and_utterances_do_not_depend_on_set_order(dump, tmp_path):
    """The paper's run listed the sets (list(...)) instead of sorting them: its target trials
    and qmf_train_wav.scp / qmf_train_speech_shape are those of the sorted generator."""
    with open(os.path.join(LOCAL, "generate_qmf_train_list.py")) as f:
        src = f.read()
    old = src.replace("= sorted(spk2utt_short_used[spk])", "= list(spk2utt_short_used[spk])")
    old = old.replace("= sorted(spk2utt_long_used[spk])", "= list(spk2utt_long_used[spk])")
    assert old != src
    runner = "import sys; sys.argv = sys.argv[1:]; exec(compile(SRC, 'gen', 'exec'))"
    new = _read(_run("generate_qmf_train_list.py", dump, tmp_path / "new", "1"), QMF_FILES)
    olds = [_read(_run("generate_qmf_train_list.py", dump, tmp_path / f"old{s}", s,
                       source=f"SRC = {old!r}\n" + runner), QMF_FILES) for s in SEEDS]
    for o in olds:
        assert _targets(o) == _targets(new)
        for n in ("qmf_train_wav.scp", "qmf_train_speech_shape"):
            assert o[n] == new[n]
    # with listed sets the non-target trials follow the hash seed
    assert len({o["qmf_train_label"] for o in olds}) > 1
