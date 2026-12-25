"""recipes/espnet/run_c2dst.sh stage 3, shell logic only (CPU, no ESPnet, < 1 min).

A tiny fake egs2/voxceleb/spk1 is built in a tmp dir with stand-ins for ESPnet's
utils/parse_options.sh and path.sh, stub list generators and scoring scripts in
local/c2dst, and a stub package placed first on PYTHONPATH: ``c2dst.espnet.spk_embed_extract``
writes small .npz files (or fails / sleeps on demand), and ``torch``, ``c2dst.model`` and
``c2dst.nn.attention`` fake the GPU count and each GPU's attention path.  Covered:
list adoption and refusal, stamp reuse and invalidation, a failing shard, the GPU-count
check without CUDA_VISIBLE_DEVICES, the per-GPU attention-path probe, --paper_lists (the
real local/paper_lists.py).
"""
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("md5sum") is None,
                                reason="needs bash and md5sum")

PARSE_OPTIONS = r'''# minimal stand-in for Kaldi's utils/parse_options.sh: --name value
while [ $# -gt 0 ]; do
    case "$1" in
        --*) name=${1#--}; name=${name//-/_}; eval "${name}=\"\$2\""; shift 2 ;;
        *) break ;;
    esac
done
'''

STUB_EXTRACT = r'''"""stub of c2dst.espnet.spk_embed_extract for tests/test_run_c2dst_stage3.py"""
import os, sys, time
import numpy as np

def main():
    a = sys.argv[1:]
    get = lambda k: a[a.index(k) + 1]
    out_dir = get("--output_dir")
    scp = get("--data_path_and_name_and_type").split(",")[0]
    log = os.environ["STUB_LOG"]
    with open(log, "a") as f:
        f.write(f"{os.getpid()} {scp}\n")
    shard = os.path.basename(out_dir)
    if os.environ.get("STUB_FAIL_SHARD") == shard:
        sys.exit(3)
    if os.environ.get("STUB_SLEEP_SHARD") == shard:
        time.sleep(30)
    ids = [line.split()[0] for line in open(scp) if line.strip()]
    if not ids:  # the real extractor fails on an empty list
        sys.exit("empty shard")
    if os.environ.get("STUB_DROP_ID") in ids:
        ids.remove(os.environ["STUB_DROP_ID"])
    if os.environ.get("STUB_EXTRA_ID"):
        ids.append(os.environ["STUB_EXTRA_ID"])
    np.savez(os.path.join(out_dir, "list_embeddings.npz"),
             **{u: np.full(4, i, np.float32) for i, u in enumerate(ids)})

if __name__ == "__main__":
    main()
'''

STUB_TORCH = r'''"""stub of torch for the stage's GPU checks: STUB_NGPU devices (default 0)"""
import os


class _Tensor:
    def __init__(self, device):
        self.is_cuda = True
        self.device = type("device", (), {"index": int(str(device).split(":")[1])})()


def empty(*shape, device=None):
    return _Tensor(device)


class cuda:
    @staticmethod
    def device_count():
        return int(os.environ.get("STUB_NGPU", "0"))

    @staticmethod
    def is_available():
        return cuda.device_count() > 0

    @staticmethod
    def get_device_name(i):
        return f"stub-gpu-{i}"
'''

STUB_ATTENTION = r'''import os


def model_na_path(model, device):
    """STUB_TRITON: one 1/0 per device (Triton runs on it or not); unset: none."""
    flags = os.environ.get("STUB_TRITON", "")
    if not (flags and flags.split(",")[int(str(device).split(":")[1])] == "1"):
        return "cuda-no-triton"
    if os.environ.get("C2DST_NA_FUSED", "1") == "0":
        return "cuda-triton-unfused"
    return "cuda-triton-fused"
'''

STUB_MODEL = r'''class C2DST:
    @classmethod
    def from_config(cls, path):
        assert open(path).read().startswith("frontend:"), path  # exp_dir/config.yaml
        return cls()

    @classmethod
    def from_pretrained(cls, ckpt, config):
        cls.from_config(config)
        if not open(ckpt).read().startswith("weights"):  # stand-in for a strict load error
            raise RuntimeError("Error(s) in loading state_dict: Missing key(s) ...")
        return cls()
'''

STUB_COHORT = r'''import os, sys
spk2utt, wav_scp, out = sys.argv[1:4]
wav = dict(l.split() for l in open(wav_scp))
open(os.environ["STUB_LOG"] + ".cohort", "a").write("x\n")  # one line per call
utts = [l.split()[1] for l in open(spk2utt)]
if os.environ.get("STUB_NO_COHORT"):  # as with num_cohort_spk 0
    utts = []
open(out + "/cohort.scp", "w").writelines(f"{u} {wav[u]}\n" for u in utts)
open(out + "/cohort_speech_shape", "w").writelines(f"{u} 16000\n" for u in utts)
open(out + "/cohort2.scp", "w").close()
open(out + "/cohort_label", "w").close()
'''

STUB_QMF = r'''import os, sys
spk2utt, wav_scp, out = sys.argv[1:4]
wav = dict(l.split() for l in open(wav_scp))
u = sorted(wav)
pairs = [(u[0], u[1], 1), (u[0], u[-1], 0)]
if os.environ.get("STUB_QMF_BAD") == "empty":
    pairs = []
open(out + "/qmf_train.scp", "w").writelines(f"{a}*{b} {wav[a]}\n" for a, b, _ in pairs)
if os.environ.get("STUB_QMF_BAD") == "fail":  # after the first of its files
    sys.exit(3)
open(out + "/qmf_train2.scp", "w").writelines(f"{a}*{b} {wav[b]}\n" for a, b, _ in pairs)
open(out + "/qmf_train_label", "w").writelines(f"{a}*{b} {l}\n" for a, b, l in pairs)
ids = sorted({x for a, b, _ in pairs for x in (a, b)})
open(out + "/qmf_train_wav.scp", "w").writelines(f"{x} {wav[x]}\n" for x in ids)
open(out + "/qmf_train_speech_shape", "w").writelines(f"{x} 16000\n" for x in ids)
'''

STUB_SCORE = r'''import sys
out = sys.argv[-1] if not sys.argv[-1].isdigit() else sys.argv[-3]
open(out, "w").write("x 0.5 1\n")
'''

STUB_EER = r'''import sys
open(sys.argv[2], "w").write("eer: 0.0, mindcf: 0.0\n")
'''


def _write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


@pytest.fixture
def egs(tmp_path):
    e = tmp_path / "spk1"
    _write(str(e / "utils/parse_options.sh"), PARSE_OPTIONS)
    _write(str(e / "path.sh"), "")
    shutil.copy(os.path.join(ROOT, "recipes/espnet/run_c2dst.sh"), e / "run_c2dst.sh")
    _write(str(e / "conf/c2dst/decode_full.yaml"), "num_eval: 1\n")
    loc = e / "local/c2dst"
    _write(str(loc / "generate_cohort_list.py"), STUB_COHORT)
    _write(str(loc / "generate_qmf_train_list.py"), STUB_QMF)
    for name in ("spk_calculate_scores_from_embeddings.py", "spk_apply_score_norm.py",
                 "spk_apply_qmf_func.py"):
        _write(str(loc / name), STUB_SCORE)
    _write(str(loc / "calculate_eer_mindcf.py"), STUB_EER)
    shutil.copy(os.path.join(ROOT, "recipes/espnet/local/paper_lists.py"), loc / "paper_lists.py")
    stub = tmp_path / "stub"
    _write(str(stub / "c2dst/__init__.py"), "")
    _write(str(stub / "c2dst/espnet/__init__.py"), "")
    _write(str(stub / "c2dst/espnet/spk_embed_extract.py"), STUB_EXTRACT)
    _write(str(stub / "c2dst/nn/__init__.py"), "")  # for the stage's attention-path probe
    _write(str(stub / "c2dst/nn/attention.py"), STUB_ATTENTION)
    _write(str(stub / "c2dst/model.py"), STUB_MODEL)
    _write(str(stub / "torch/__init__.py"), STUB_TORCH)
    d = e / "dump/raw"
    wav = {f"s{s}/u{i}": f"/data/s{s}/u{i}.wav" for s in range(3) for i in range(3)}
    _write(str(d / "voxceleb2_dev/wav.scp"), "".join(f"{u} {p}\n" for u, p in wav.items()))
    _write(str(d / "voxceleb2_dev/utt2spk"), "".join(f"{u} {u[:2]}\n" for u in wav))
    _write(str(d / "voxceleb2_dev/spk2utt"),
           "".join(f"s{s} " + " ".join(f"s{s}/u{i}" for i in range(3)) + "\n" for s in range(3)))
    test = {f"t{i}": f"/data/t{i}.wav" for i in range(4)}
    _write(str(d / "voxceleb1_test/wav.scp"), "".join(f"{u} {p}\n" for u, p in test.items()))
    for f, col in (("trial.scp", "/data/t0.wav"), ("trial2.scp", "/data/t1.wav"),
                   ("trial_label", "1")):
        _write(str(d / "voxceleb1_test" / f), f"t0*t1 {col}\n")
    _write(str(e / "exp/x/config.yaml"), "frontend: x\n")
    _write(str(e / "exp/x/model.pth"), "weights v1\n")
    env = dict(os.environ, PYTHONPATH=str(stub), STUB_LOG=str(tmp_path / "extract.log"),
               C2DST_AUTOLOAD="0")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("C2DST_NA_FUSED", None)
    return e, env


def _run(egs, *args, ngpu=0, **extra_env):
    e, env = egs
    env = dict(env, **extra_env)
    cmd = ["bash", "run_c2dst.sh", "--stage", "3", "--stop_stage", "3", "--ngpu", str(ngpu),
           "--exp_dir", "exp/x", "--inference_model", "model.pth", *args]
    return subprocess.run(cmd, cwd=e, env=env, capture_output=True, text=True, timeout=120)


def _calls(egs):
    log = egs[1]["STUB_LOG"]
    return open(log).read().splitlines() if os.path.exists(log) else []


def _md5s(d):
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest()
            for f in sorted(os.listdir(d)) if not f.startswith(".")}


LISTS = "dump/raw/voxceleb2_dev/c2dst_lists"


def test_fresh_run_then_reuse_then_invalidate(egs):
    e, _ = egs
    r = _run(egs)
    assert r.returncode == 0, r.stderr
    assert len(_calls(egs)) == 3  # test, cohort, QMF lists
    assert os.path.exists(e / LISTS / ".cohort_done") and os.path.exists(e / LISTS / ".qmf_done")
    assert "voxceleb1_test qmf: eer: 0.0" in r.stdout

    r = _run(egs)
    assert r.returncode == 0, r.stderr
    assert len(_calls(egs)) == 3 and r.stdout.count("Reusing") == 3

    (e / "exp/x/model.pth").write_text("weights v2\n")  # another model: new stamp
    r = _run(egs)
    assert r.returncode == 0, r.stderr
    assert len(_calls(egs)) == 6 and "Reusing" not in r.stdout

    r = _run(egs, "--reextract", "true")
    assert r.returncode == 0 and len(_calls(egs)) == 9


def test_complete_lists_without_markers_are_adopted(egs):
    e, _ = egs
    assert _run(egs).returncode == 0
    lists = e / LISTS
    for m in (".cohort_done", ".qmf_done"):
        os.remove(lists / m)
    (lists / "qmf_train_label").write_text("paper*list 1\n" * 2)  # "copied in" content
    before = _md5s(lists)
    r = _run(egs)
    assert r.returncode == 0, r.stderr
    assert "Using the existing cohort lists" in r.stdout and "Using the existing qmf" in r.stdout
    assert _md5s(lists) == before
    assert os.path.exists(lists / ".cohort_done") and os.path.exists(lists / ".qmf_done")


def test_incomplete_lists_stop_and_stay(egs):
    e, _ = egs
    assert _run(egs).returncode == 0
    lists = e / LISTS
    os.remove(lists / "cohort_label")
    os.remove(lists / ".cohort_done")
    before = _md5s(lists)
    r = _run(egs)
    assert r.returncode == 1
    assert "incomplete cohort lists" in r.stderr and "cohort_label" in r.stderr
    assert _md5s(lists) == before

    (lists / "cohort_label").write_text("")
    (lists / "qmf_train_label").write_text("")
    os.remove(lists / ".qmf_done")
    r = _run(egs)
    assert r.returncode == 1 and "qmf_train_label is empty" in r.stderr


def test_failing_shard_stops_the_others(egs):
    e, env = egs
    t0 = time.time()
    r = _run(egs, ngpu=2, CUDA_VISIBLE_DEVICES="0,1", STUB_FAIL_SHARD="0",
             STUB_SLEEP_SHARD="1")
    assert r.returncode == 1 and "extraction failed" in r.stderr, r.stderr
    assert time.time() - t0 < 25  # did not wait for the sleeping shard
    pids = [int(line.split()[0]) for line in _calls(egs)]
    assert len(pids) == 2
    for pid in pids:
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        if alive:  # a zombie or still running: give it a moment, then fail
            time.sleep(1)
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    assert not os.path.exists(e / "exp/x/inference_c2dst/test_embeddings.npz")


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.parametrize("sig,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143),
                                      (signal.SIGHUP, 129)])
def test_signal_stops_the_shards(egs, sig, code):
    """The script gets the signal while one shard has finished and the other one sleeps."""
    e, env = egs
    env = dict(env, STUB_SLEEP_SHARD="1", CUDA_VISIBLE_DEVICES="0,1")
    p = subprocess.Popen(["bash", "run_c2dst.sh", "--stage", "3", "--stop_stage", "3", "--ngpu", "2",
                          "--exp_dir", "exp/x", "--inference_model", "model.pth"], cwd=e, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while len(_calls(egs)) < 2 and time.time() - t0 < 60:
            time.sleep(0.1)
        pids = {line.split()[1].split("/")[-3]: int(line.split()[0]) for line in _calls(egs)}
        assert sorted(pids) == ["0", "1"] and not _gone(pids["1"])
        p.send_signal(sig)
        assert p.wait(timeout=20) == code
        assert _gone(pids["0"]) and _gone(pids["1"])  # waited for, not left behind
    finally:
        p.kill()
    infer = e / "exp/x/inference_c2dst"
    assert not (infer / "test_embeddings.npz").exists()
    assert not (infer / "test_embeddings.stamp").exists()
    n = len(_calls(egs))
    r = _run(egs, ngpu=2, CUDA_VISIBLE_DEVICES="0,1")  # extracts all three lists again
    assert r.returncode == 0, r.stderr
    assert len(_calls(egs)) == n + 6 and "Reusing" not in r.stdout


@pytest.mark.parametrize("extra_env,msg", [
    ({"STUB_DROP_ID": "t2"}, "1 ids of"),                  # an utterance without embedding
    ({"STUB_EXTRA_ID": "zz_extra"}, "1 not in the list"),  # an embedding not in the list
])
def test_merge_keys_must_equal_the_list(egs, extra_env, msg):
    e, _ = egs
    r = _run(egs, **extra_env)
    assert r.returncode == 1 and msg in r.stderr, r.stderr
    assert not os.path.exists(e / "exp/x/inference_c2dst/test_embeddings.npz")
    assert not os.path.exists(e / "exp/x/inference_c2dst/test_embeddings.stamp")


def test_same_id_with_two_paths_in_test_sets_stops(egs):
    e, _ = egs
    other = e / "dump/raw/other_test"
    shutil.copytree(e / "dump/raw/voxceleb1_test", other)
    (other / "wav.scp").write_text("t0 /elsewhere/t0.wav\n")
    r = _run(egs, "--test_sets", "voxceleb1_test other_test")
    assert r.returncode == 1
    assert "utterance ids with different paths" in r.stderr and "t0" in r.stderr
    assert _calls(egs) == []  # stopped before any extraction



def test_ngpu_above_visible_gpus_stops(egs):
    """No CUDA_VISIBLE_DEVICES: --ngpu is checked against torch.cuda.device_count()."""
    r = _run(egs, ngpu=4, STUB_NGPU="2")
    assert r.returncode == 1
    assert "--ngpu 4 but PyTorch sees 2 GPU(s)" in r.stderr, r.stderr
    assert _calls(egs) == []


def test_gpus_with_different_attention_paths_stop(egs):
    r = _run(egs, ngpu=2, STUB_NGPU="2", STUB_TRITON="1,0")
    assert r.returncode == 1
    assert "take different attention paths" in r.stderr, r.stderr
    assert "stub-gpu-0: cuda-triton-fused" in r.stderr
    assert "stub-gpu-1: cuda-no-triton" in r.stderr
    assert _calls(egs) == []  # stopped before any extraction


@pytest.mark.parametrize("triton,fused,na", [("1,1", None, "cuda-triton-fused"),
                                             ("1,1", "0", "cuda-triton-unfused"),
                                             ("0,0", None, "cuda-no-triton")])
def test_attention_path_in_stamp(egs, triton, fused, na):
    e, _ = egs
    extra = {"STUB_NGPU": "2", "STUB_TRITON": triton}
    if fused is not None:
        extra["C2DST_NA_FUSED"] = fused
    r = _run(egs, ngpu=2, **extra)
    assert r.returncode == 0, r.stderr
    stamp = (e / "exp/x/inference_c2dst/test_embeddings.stamp").read_text()
    assert f" na {na} " in stamp, stamp
    assert len(_calls(egs)) == 6  # 3 lists x 2 shards



def _paper_ids(tmp_path, cohort=("s0/u0", "s1/u0")):
    d = tmp_path / "paper_ids"
    _write(str(d / "cohort_speech_shape"), "".join(f"{u} 16000\n" for u in cohort))
    _write(str(d / "qmf_train_label"), "s0/u0*s0/u1 1\ns0/u0*s2/u2 0\n")
    _write(str(d / "qmf_train_speech_shape"), "s0/u0 16000\ns0/u1 32000\ns2/u2 16000\n")
    return d


def test_paper_lists_rebuilt_with_local_paths(egs, tmp_path):
    e, _ = egs
    ids = _paper_ids(tmp_path)
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 0, r.stderr
    lists = e / LISTS
    assert (lists / "cohort.scp").read_text() == "s0/u0 /data/s0/u0.wav\ns1/u0 /data/s1/u0.wav\n"
    assert (lists / "qmf_train.scp").read_text() == ("s0/u0*s0/u1 /data/s0/u0.wav\n"
                                                     "s0/u0*s2/u2 /data/s0/u0.wav\n")
    assert (lists / "qmf_train2.scp").read_text() == ("s0/u0*s0/u1 /data/s0/u1.wav\n"
                                                      "s0/u0*s2/u2 /data/s2/u2.wav\n")
    assert (lists / "qmf_train_wav.scp").read_text() == (
        "s0/u0 /data/s0/u0.wav\ns0/u1 /data/s0/u1.wav\ns2/u2 /data/s2/u2.wav\n")
    for f in ("cohort_speech_shape", "qmf_train_label", "qmf_train_speech_shape"):
        assert (lists / f).read_text() == (ids / f).read_text()
    assert (lists / "cohort2.scp").read_text() == "" and (lists / "cohort_label").read_text() == ""
    assert os.path.exists(lists / ".cohort_done") and os.path.exists(lists / ".qmf_done")
    assert not [f for f in os.listdir(lists) if f.startswith(".tmp_")]

    r = _run(egs, "--paper_lists", str(ids))  # the same lists again: accepted, reused
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("Reusing") == 3


def test_paper_lists_missing_id_stops(egs, tmp_path):
    e, _ = egs
    ids = _paper_ids(tmp_path, cohort=("s0/u0", "zz/u9"))
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 1
    assert "1 utterance ids of" in r.stderr and "zz/u9" in r.stderr, r.stderr
    lists = e / LISTS
    assert sorted(os.listdir(lists)) == []  # nothing written, no temporary directory left
    assert _calls(egs) == []


def test_paper_lists_differ_from_present_set_stops(egs, tmp_path):
    e, _ = egs
    assert _run(egs).returncode == 0  # generated (stub) lists
    lists = e / LISTS
    before = _md5s(lists)
    r = _run(egs, "--paper_lists", str(_paper_ids(tmp_path)))
    assert r.returncode == 1
    assert "differs from the list rebuilt from" in r.stderr, r.stderr
    assert _md5s(lists) == before
    assert not [f for f in os.listdir(lists) if f.startswith(".tmp_")]


def test_paper_lists_dir_incomplete_stops(egs, tmp_path):
    ids = _paper_ids(tmp_path)
    os.remove(ids / "qmf_train_label")
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 1 and "qmf_train_label missing or empty" in r.stderr



def test_list_kind_recorded_and_checked(egs, tmp_path):
    """The markers record paper / generated; a run without --paper_lists does not reuse
    the paper's lists, and a run with it does not accept generated ones."""
    e, _ = egs
    lists = e / LISTS
    ids = _paper_ids(tmp_path)
    assert _run(egs, "--paper_lists", str(ids)).returncode == 0
    for m in (".cohort_done", ".qmf_done"):
        assert (lists / m).read_text() == "paper\n"
    before = _md5s(lists)
    r = _run(egs)  # without --paper_lists
    assert r.returncode == 1
    assert "holds the paper's cohort lists (made with --paper_lists)" in r.stderr, r.stderr
    assert _md5s(lists) == before

    shutil.rmtree(lists)
    assert _run(egs).returncode == 0  # generated (stub) lists
    for m in (".cohort_done", ".qmf_done"):
        assert (lists / m).read_text() == "generated\n"
    before = _md5s(lists)
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 1 and "differs from the list rebuilt from" in r.stderr
    assert _md5s(lists) == before
    assert _run(egs).returncode == 0  # the generated lists are still used without it


def _state(d):
    """Every file of the list directory with its content, markers included."""
    return {f: (d / f).read_text() for f in sorted(os.listdir(d))}


def test_paper_cohort_equal_but_other_qmf_changes_nothing(egs, tmp_path):
    """The generated cohort set equals the paper's, the generated QMF set does not: the run
    stops without marking the cohort set as the paper's."""
    e, _ = egs
    assert _run(egs).returncode == 0
    before = _state(e / LISTS)
    ids = _paper_ids(tmp_path, cohort=("s0/u0", "s1/u0", "s2/u0"))  # the stub's cohort
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 1
    assert "/qmf_train_speech_shape differs from the list rebuilt from" in r.stderr, r.stderr
    assert _state(e / LISTS) == before
    r = _run(egs)  # the generated lists are still accepted
    assert r.returncode == 0, r.stderr


def test_equal_generated_sets_become_paper(egs, tmp_path):
    e, _ = egs
    ids = _paper_ids(tmp_path)
    assert _run(egs, "--paper_lists", str(ids)).returncode == 0
    lists = e / LISTS
    (lists / ".cohort_done").write_text("generated\n")
    os.remove(lists / ".qmf_done")
    before = _md5s(lists)
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 0, r.stderr
    assert _md5s(lists) == before
    assert [(lists / m).read_text() for m in (".cohort_done", ".qmf_done")] == ["paper\n"] * 2


def test_paper_lists_missing_qmf_id_writes_nothing(egs, tmp_path):
    e, _ = egs
    ids = _paper_ids(tmp_path)  # the cohort ids are all in wav.scp
    (ids / "qmf_train_label").write_text("s0/u0*s0/u1 1\ns0/u0*zz/u9 0\n")
    (ids / "qmf_train_speech_shape").write_text("s0/u0 16000\ns0/u1 32000\nzz/u9 16000\n")
    r = _run(egs, "--paper_lists", str(ids))
    assert r.returncode == 1 and "zz/u9" in r.stderr, r.stderr
    assert os.listdir(e / LISTS) == [] and _calls(egs) == []


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("marker", [".cohort_done", ".qmf_done"])
@pytest.mark.parametrize("value", ["", "papers\n"])
def test_marker_with_unknown_value_stops(egs, tmp_path, marker, value, paper):
    e, _ = egs
    ids = _paper_ids(tmp_path)
    args = ("--paper_lists", str(ids)) if paper else ()
    assert _run(egs, *args).returncode == 0
    (e / LISTS / marker).write_text(value)
    before = _state(e / LISTS)
    r = _run(egs, *args)
    assert r.returncode == 1
    assert f"{marker} holds '{value.strip()}' instead of paper, generated or adopted" in r.stderr
    assert _state(e / LISTS) == before


@pytest.mark.parametrize("name", ["cohort.scp", "qmf_train2.scp"])
def test_empty_list_with_marker_stops(egs, name):
    e, _ = egs
    assert _run(egs).returncode == 0
    (e / LISTS / name).write_text("")
    before = _state(e / LISTS)
    r = _run(egs)
    assert r.returncode == 1 and f"{name} is empty" in r.stderr, r.stderr
    assert _state(e / LISTS) == before


def test_empty_new_list_stops(egs):
    e, _ = egs
    r = _run(egs, STUB_NO_COHORT="1")
    assert r.returncode == 1 and "the new cohort.scp is empty" in r.stderr, r.stderr
    assert os.listdir(e / LISTS) == [] and _calls(egs) == []


COHORT_FILES = ["cohort.scp", "cohort2.scp", "cohort_label", "cohort_speech_shape"]


@pytest.mark.parametrize("kind", ["generated", "adopted"])
@pytest.mark.parametrize("bad,msg", [("fail", "the qmf lists were not generated"),
                                     ("empty", "the new qmf_train.scp is empty")])
def test_qmf_failure_keeps_the_cohort_and_the_next_run_goes_on(egs, bad, msg, kind):
    """The cohort set, new (generated) or found without marker (adopted), is stored when the QMF
    generator fails or gives empty lists; the next run generates only the QMF set."""
    e, env = egs
    lists, calls = e / LISTS, env["STUB_LOG"] + ".cohort"
    if kind == "adopted":  # as copied from elsewhere: not what the generator would write
        for f in COHORT_FILES:
            _write(str(lists / f), "")
        (lists / "cohort.scp").write_text("s1/u2 /data/s1/u2.wav\n")
        (lists / "cohort_speech_shape").write_text("s1/u2 16000\n")
    found = _state(lists) if kind == "adopted" else None

    r = _run(egs, STUB_QMF_BAD=bad)
    assert r.returncode == 1 and msg in r.stderr, r.stderr
    assert _calls(egs) == []  # stopped before any extraction
    kept = _state(lists)  # fails on a directory, such as a .tmp_* left behind
    assert sorted(kept) == sorted([".cohort_done", *COHORT_FILES])
    assert kept[".cohort_done"] == f"{kind}\n"
    if found is not None:
        assert {f: kept[f] for f in COHORT_FILES} == found
    generated = 1 if kind == "generated" else 0
    assert os.path.exists(calls) == bool(generated)

    r = _run(egs)
    assert r.returncode == 0, r.stderr
    after = _state(lists)
    assert {f: after[f] for f in kept} == kept
    assert sorted(set(after) - set(kept)) == [
        ".qmf_done", "qmf_train.scp", "qmf_train2.scp", "qmf_train_label",
        "qmf_train_speech_shape", "qmf_train_wav.scp"]
    assert after[".qmf_done"] == "generated\n" and after["qmf_train.scp"]
    n = len(open(calls).read().splitlines()) if os.path.exists(calls) else 0
    assert n == generated  # the cohort generator was not called again


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("moves", [1, 3, 6])
def test_interrupted_between_moves_stops_next_run(egs, tmp_path, moves, paper):
    """SIGKILL after ``moves`` list files were moved in (4 cohort, 5 QMF files)."""
    e, env = egs
    bin_dir, log = tmp_path / "bin", tmp_path / "mv.log"
    _write(str(bin_dir / "mv"), f'''#!/usr/bin/env bash
{shutil.which("mv")} "$@"; echo x >> {log}
[ "$(wc -l < {log})" -lt {moves} ] || kill -9 $PPID
''', 0o755)
    args = ("--paper_lists", str(_paper_ids(tmp_path))) if paper else ()
    r = _run(egs, *args, PATH=f"{bin_dir}:{env['PATH']}")
    assert r.returncode == -signal.SIGKILL
    lists = e / LISTS
    before = {f: (lists / f).read_text() for f in os.listdir(lists) if not f.startswith(".tmp_")}
    assert len([f for f in before if not f.startswith(".")]) == moves
    for again in (args, ()):
        r = _run(egs, *again)
        assert r.returncode == 1, r.stderr
        assert "incomplete" in r.stderr or "holds the paper's" in r.stderr
        assert {f: (lists / f).read_text() for f in before} == before
    assert _calls(egs) == []


def test_adopted_marker(egs):
    e, _ = egs
    assert _run(egs).returncode == 0
    lists = e / LISTS
    for m in (".cohort_done", ".qmf_done"):
        os.remove(lists / m)
    assert _run(egs).returncode == 0
    assert (lists / ".qmf_done").read_text() == "adopted\n"



@pytest.mark.parametrize("ngpu", [0, 2])
def test_model_file_that_does_not_load_stops(egs, ngpu):
    e, _ = egs
    (e / "exp/x/model.pth").write_text("{'model': ...}\n")
    r = _run(egs, ngpu=ngpu, STUB_NGPU="2", STUB_TRITON="1,1")
    assert r.returncode == 1
    assert "does not load into the model of exp/x/config.yaml" in r.stderr, r.stderr
    assert "Missing key" in r.stderr
    assert _calls(egs) == []



@pytest.mark.parametrize("ngpu", ["-1", "", "08", "two", "1.5", "+1", " 1"])
def test_ngpu_must_be_a_decimal_integer(egs, ngpu):
    e, _ = egs
    r = _run(egs, ngpu=ngpu, CUDA_VISIBLE_DEVICES="0,1")
    assert r.returncode == 1
    assert f"--ngpu '{ngpu}'" in r.stderr, r.stderr
    assert _calls(egs) == [] and not (e / LISTS).exists()


@pytest.mark.parametrize("model", ["../y/model.pth", "sub/model.pth", "ABS"])
def test_inference_model_must_be_a_file_name(egs, model):
    """Weights of another experiment would be scored with this exp_dir's config.yaml."""
    e, _ = egs
    shutil.copytree(e / "exp/x", e / "exp/y")
    shutil.copytree(e / "exp/x", e / "exp/x/sub")
    if model == "ABS":
        model = str(e / "exp/y/model.pth")
    r = _run(egs, "--inference_model", model)
    assert r.returncode == 1
    assert "not a path" in r.stderr and "--exp_dir" in r.stderr, r.stderr
    assert _calls(egs) == [] and not (e / LISTS).exists()


@pytest.mark.parametrize("linked", ["model.pth", "config.yaml"])
def test_link_into_another_experiment_stops(egs, linked):
    e, _ = egs
    shutil.copytree(e / "exp/x", e / "exp/y")
    (e / "exp/x" / linked).unlink()
    (e / "exp/x" / linked).symlink_to(os.path.join("..", "y", linked))
    r = _run(egs)
    assert r.returncode == 1
    assert f"{e}/exp/y" in r.stderr and "symbolic links resolved" in r.stderr, r.stderr
    assert _calls(egs) == [] and not (e / LISTS).exists()
    assert not (e / "exp/x/inference_c2dst").exists()


@pytest.mark.parametrize("case", ["latest.pth", "exp_dir", "both"])
def test_links_of_one_experiment_are_accepted(egs, case):
    e, _ = egs
    x = e / "exp/x"
    if case == "latest.pth":  # as ESPnet writes it
        (x / "model.pth").rename(x / "2epoch.pth")
        (x / "model.pth").symlink_to("2epoch.pth")
    elif case == "exp_dir":
        x.rename(e / "real")
        x.symlink_to(e / "real")
    else:
        shutil.copytree(x, e / "exp/y")
        for f in ("model.pth", "config.yaml"):
            (x / f).unlink()
            (x / f).symlink_to(e / "exp/y" / f)
    r = _run(egs)
    assert r.returncode == 0, r.stderr
    assert (x / "inference_c2dst/voxceleb1_test_metrics_qmf").exists()


def test_many_ids_with_two_paths_stop_with_message(egs):
    """More duplicate ids than a pipe holds (head -3 under pipefail exited 141 silently)."""
    e, _ = egs
    d = e / "dump/raw"
    ids = [f"t{i:06d}" for i in range(30000)]
    for name, root in (("voxceleb1_test", "/a"), ("other_test", "/b")):
        if name == "other_test":
            shutil.copytree(d / "voxceleb1_test", d / name)
        (d / name / "wav.scp").write_text("".join(f"{u} {root}/{u}.wav\n" for u in ids))
    r = _run(egs, "--test_sets", "voxceleb1_test other_test")
    assert r.returncode == 1, (r.returncode, r.stderr[-500:])
    assert "utterance ids with different paths" in r.stderr and "t000000" in r.stderr
    assert _calls(egs) == []



def test_fewer_utterances_than_gpus(egs):
    """The QMF and cohort stub lists have 3 utterances: with 4 GPUs no shard is empty."""
    e, _ = egs
    r = _run(egs, ngpu=4, CUDA_VISIBLE_DEVICES="0,1,2,3")
    assert r.returncode == 0, r.stderr
    assert len(_calls(egs)) == 4 + 3 + 3  # test set (4), cohort (3), QMF (3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
