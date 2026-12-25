"""ESPnet plugin on CPU: preprocessor lists, crops and noise SNR, random iterator partial epochs and
worker seeds, extractor batching and autocast, the AMP switch.  Needs ESPnet."""
import os
import random
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("espnet2")

from c2dst.espnet import register  # noqa: E402

register()

from c2dst.espnet import extract_embed as ee  # noqa: E402
from c2dst.espnet import random_iterator as ri  # noqa: E402
from c2dst.espnet.preprocessor import SpkPreprocessorFull  # noqa: E402


# --------------------------------------------------------------------------- #
# preprocessor
# --------------------------------------------------------------------------- #
def test_preprocessor_eval_crops():
    """num_eval crops with evenly spaced starts; duration < 0: the whole utterance, cut into
    crops only when it is longer.  noise_info None with prob 1.0 is no error at evaluation."""
    def crops(duration, samples):
        p = SpkPreprocessorFull(train=False, target_duration=duration, sample_rate=1000,
                                num_eval=4)
        assert p.noises == []
        out = p("u", {"speech": np.arange(1.0, samples + 1), "speech2": -np.arange(9000.0),
                      "spk_labels": "1", "task_tokens": "2"})
        assert out["speech2"].shape == (4, 1000)
        np.testing.assert_array_equal(out["speech2"][:, 0], [0, -2666, -5333, -8000])
        assert (out["spk_labels"], out["task_tokens"]) == ([1], [2])
        return out["speech"]

    x = np.arange(1.0, 5001)
    for duration in (1.0, -1.0):
        np.testing.assert_array_equal(crops(duration, 5000),
                                      [x[s:s + 1000] for s in (0, 1333, 2666, 4000)])
    np.testing.assert_array_equal(crops(-1.0, 999), x[None, :999])
    # a short utterance is repeated up to one sample more than the crop, as in ESPnet
    repeated = np.resize(x[:400], 1001)
    np.testing.assert_array_equal(crops(1.0, 400), [repeated[s:s + 1000] for s in (0, 0, 0, 1)])


def test_preprocessor_eval_does_not_read_lists():
    p = SpkPreprocessorFull(train=False, target_duration=-2560, noise_apply_prob=0.5,
                            noise_info=[[1.0, "/missing.scp", [1, 1], [0, 5]]],
                            rir_scp="/missing_rirs.scp", rir_apply_prob=0.5)
    assert p.noises == [] and p.rirs is None


def test_preprocessor_train_requires_lists(tmp_path):
    s2u = tmp_path / "spk2utt"
    s2u.write_text("a u1\n")
    empty = tmp_path / "empty.scp"
    empty.write_text("")
    one = tmp_path / "one.scp"
    one.write_text("n /x.wav\n")
    kw = dict(train=True, target_duration=3.0, spk2utt=str(s2u))
    with pytest.raises(ValueError):
        SpkPreprocessorFull(**kw, rir_apply_prob=0.5, noise_apply_prob=0.0)
    with pytest.raises(ValueError):
        SpkPreprocessorFull(**kw, rir_apply_prob=0.0, noise_apply_prob=0.5, noise_info=[])
    with pytest.raises(ValueError):
        SpkPreprocessorFull(**kw, rir_apply_prob=0.0, noise_apply_prob=0.5,
                            noise_info=[[1.0, str(empty), [1, 1], [0, 5]]])
    p = SpkPreprocessorFull(**kw, rir_scp=str(one), rir_apply_prob=0.5, noise_apply_prob=0.5,
                            noise_info=[[1.0, str(one), [1, 1], [0, 5]]])
    assert p.noises == [["/x.wav"]] and len(p.rirs) == 1
    # probabilities 0 (LMFT): no lists needed
    SpkPreprocessorFull(**kw, rir_apply_prob=0.0, noise_apply_prob=0.0)


def _train_preprocessor(tmp_path, samples, snr=None, noise_samples=0):
    """Training preprocessor with crops of ``samples``; with ``snr`` it adds noise at that SNR
    to every utterance."""
    (tmp_path / "spk2utt").write_text("a u1\n")
    kw = dict(noise_apply_prob=0.0)
    if snr is not None:
        soundfile = pytest.importorskip("soundfile")
        noise = np.random.default_rng(1).standard_normal(noise_samples) * 0.2
        soundfile.write(tmp_path / "n.wav", noise, 16000, subtype="DOUBLE")
        (tmp_path / "n.scp").write_text(f"n {tmp_path}/n.wav\n")
        kw = dict(noise_apply_prob=1.0,
                  noise_info=[[1.0, str(tmp_path / "n.scp"), [1, 1], [snr, snr]]])
    p = SpkPreprocessorFull(train=True, target_duration=samples / 16000,
                            spk2utt=str(tmp_path / "spk2utt"), rir_apply_prob=0.0, **kw)
    assert p.target_duration == samples
    return p


@pytest.mark.parametrize("noise_samples", [1000, 4000, 9000])
def test_preprocessor_noise_snr(tmp_path, noise_samples):
    """Power of the speech over that of what was added: the SNR of the list, for noise files
    shorter than, as long as and longer than the crop."""
    speech = np.random.default_rng(0).standard_normal(4000)
    p = _train_preprocessor(tmp_path, 4000, snr=7.0, noise_samples=noise_samples)
    added = p("u", {"speech": speech})["speech"] - speech
    # 0.02 dB: the 1e-4 that the code adds to both powers
    assert 10 * np.log10(np.mean(speech ** 2) / np.mean(added ** 2)) == pytest.approx(7, abs=0.02)


def test_preprocessor_labels_are_lines_of_spk2utt(tmp_path):
    speakers = ["s9", "s10", "a", "sp0.9-s9"]  # not in sorted order
    (tmp_path / "spk2utt").write_text("".join(f"{s} {s}-u1 {s}-u2\n" for s in speakers))
    p = SpkPreprocessorFull(train=True, target_duration=1.0, spk2utt=str(tmp_path / "spk2utt"),
                            rir_apply_prob=0.0, noise_apply_prob=0.0)
    assert p.nspk == len(speakers)
    for i, s in enumerate(speakers):
        label = p("u", {"speech": np.zeros(16000), "spk_labels": s})["spk_labels"]
        assert label.dtype == np.int64 and label.tolist() == [i]


def test_preprocessor_repeats_short_utterances(tmp_path):
    p = _train_preprocessor(tmp_path, 1000)
    x = np.arange(1.0, 401)
    np.testing.assert_array_equal(p("u", {"speech": x})["speech"], np.resize(x, 1000))


def test_preprocessor_random_crops(tmp_path):
    p = _train_preprocessor(tmp_path, 1000)
    random.seed(0)
    starts = []
    for _ in range(200):
        out = p("u", {"speech": np.arange(5000.0)})["speech"]
        np.testing.assert_array_equal(out, np.arange(out[0], out[0] + 1000))
        starts.append(out[0])
    assert min(starts) < 400 and max(starts) > 3600  # of 0 to 4000


def test_preprocessor_random_noise_offsets(tmp_path):
    p = _train_preprocessor(tmp_path, 1000, snr=0.0, noise_samples=5000)
    noise = np.random.default_rng(1).standard_normal(5000) * 0.2
    speech = np.random.default_rng(0).standard_normal(1000)
    np.random.seed(0)
    starts = [np.argmax(np.correlate(noise, p("u", {"speech": speech})["speech"] - speech))
              for _ in range(50)]
    assert min(starts) < 1000 and max(starts) > 3000  # of 0 to 4000


# --------------------------------------------------------------------------- #
# random iterator
# --------------------------------------------------------------------------- #
def _factory(tmp_path, num_iters, n_utt=40, batch_size=4):
    c2u = tmp_path / "category2utt"
    with open(c2u, "w") as f:
        for s in range(4):
            f.write(f"s{s} " + " ".join(f"s{s}_u{i}" for i in range(n_utt // 4)) + "\n")
    sargs = dict(batch_size=batch_size, category2utt_file=str(c2u), epoch=1,
                 num_batches=None, distributed=False)
    batches = list(ri.RandomSampler(**sargs))
    return ri.RandomIterFactory(dataset=list(range(10)), batches=batches,
                                num_iters_per_epoch=num_iters, seed=0,
                                sampler_args=sargs, shuffle=True), len(batches)


def test_partial_epoch_only_for_one_epoch(tmp_path):
    f, n = _factory(tmp_path, num_iters=6)
    assert n == 10
    assert len(list(f.build_iter(1).batch_sampler)) == 6
    with pytest.raises(ValueError):
        f.build_iter(2)
    full, _ = _factory(tmp_path, num_iters=10)
    for epoch in (1, 2, 3):
        assert len(list(full.build_iter(epoch).batch_sampler)) == 10


def test_more_than_one_pass_raises(tmp_path):
    f, n = _factory(tmp_path, num_iters=11)
    assert n == 10
    for epoch in (1, 2):
        with pytest.raises(ValueError, match="larger than the 10 batches"):
            f.build_iter(epoch)


def test_worker_seed_rank0_unchanged():
    ri._worker_init_fn(3, base_seed=5)
    a = np.random.random()
    np.random.seed(8)
    assert a == np.random.random()  # rank 0: base_seed + worker_id, as before
    ri._worker_init_fn(3, base_seed=5, rank=1)
    assert np.random.random() != a


# --------------------------------------------------------------------------- #
# extractor
# --------------------------------------------------------------------------- #
class _Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.autocast = []

    def forward(self, speech, spk_labels=None, extract_embd=True, task_tokens=None):
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        return speech.mean(-1, keepdim=True).repeat(1, 4) * self.w


def _extract(model, items, bs, tmp_path):
    iterator = [([u], {"speech": torch.from_numpy(x)[None]}) for u, x in items]
    opts = SimpleNamespace(ngpu=0, use_amp=True)
    dist = SimpleNamespace(distributed=False)
    ee.extract_embed(None, model, iterator, None, opts, dist, str(tmp_path), bs)
    return dict(np.load(tmp_path / "embeddings0.npz"))


def test_extract_rejects_mixed_lengths(tmp_path):
    items = [("a", np.ones((1, 100), np.float32)), ("b", np.ones((1, 120), np.float32))]
    with pytest.raises(ValueError):
        _extract(_Stub(), items, 2, tmp_path)
    out = _extract(_Stub(), items, 1, tmp_path)
    assert sorted(out) == ["a", "b"]
    same = [("a", np.ones((1, 100), np.float32)), ("b", 2 * np.ones((1, 100), np.float32))]
    out = _extract(_Stub(), same, 2, tmp_path)
    assert out["b"][0, 0] == 2.0


def test_extract_no_cpu_bf16_with_sm80_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
    m = _Stub()
    _extract(m, [("a", np.ones((1, 100), np.float32))], 1, tmp_path)
    assert m.autocast == [False]


# --------------------------------------------------------------------------- #
# AMP switch: only inside training epochs of a C2D-ST model
# --------------------------------------------------------------------------- #
_AMP_SCRIPT = r"""
import sys
import torch
torch.cuda.is_available = lambda: True                 # a GPU without native bf16
torch.cuda.is_bf16_supported = lambda **k: True        # as PyTorch reports on sm75
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_capability = lambda *a: (7, 5)
import espnet2.train.trainer as tr
tr.autocast_args.clear(); tr.autocast_args["dtype"] = torch.bfloat16
BF16 = {"dtype": torch.bfloat16}

from c2dst.espnet import register
register()                                             # from an unregistered state
assert tr.autocast_args == BF16, ("after register", tr.autocast_args)

from espnet2.tasks import spk as spk_task
from c2dst.model import LMFT_CONFIG
other = spk_task.encoder_choices.get_class("ecapa_tdnn")(input_size=80)
c2dst = spk_task.encoder_choices.get_class("redimnat1_encoder")(
    input_size=80, **LMFT_CONFIG["encoder_conf"])
assert tr.autocast_args == BF16, ("after building the encoders", tr.autocast_args)

import c2dst.espnet as plug
seen = []
for name in ("train_one_epoch",):
    plug._ORIG[name] = lambda cls, *a, **k: seen.append(dict(tr.autocast_args))
    meth = getattr(tr.Trainer, name)
    meth(model=torch.nn.Sequential(c2dst))             # keyword, as Trainer.run passes it
    meth(torch.nn.Sequential(other))
    assert tr.autocast_args == BF16, ("after the call", tr.autocast_args)
assert seen == [{}, BF16], seen
assert "validate_one_epoch" not in plug._ORIG
print("ok")
"""


def test_amp_switch_scoped_to_c2dst_epochs():
    import subprocess

    out = subprocess.run([sys.executable, "-c", _AMP_SCRIPT], capture_output=True, text=True,
                         env=dict(os.environ, C2DST_AUTOLOAD="0"))
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]


# --------------------------------------------------------------------------- #
# pooling chn_attn_stat on the ESPnet path: legacy before ESPnet 202409, refused after
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE_LMFT = os.path.join(ROOT, "recipes", "espnet", "conf", "c2dst_lmft.yaml")
RECORD_LMFT = os.path.join(ROOT, "configs", "c2dst_lmft.yaml")


def _experiment_config(tmp_path, **override):
    """config.yaml as spk_train writes it for the recipe LMFT conf, with ``override``."""
    import yaml

    from c2dst.espnet.make_config import make_config

    cfg = make_config(RECIPE_LMFT, spk_num=4)
    cfg.update(override)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _pooling_classes():
    from espnet2.tasks.spk import pooling_choices

    return (pooling_choices.get_class("chn_attn_stat_legacy"),
            pooling_choices.get_class("chn_attn_stat"))


def test_build_model_paper_config_gets_legacy_pooling(tmp_path):
    """A 202402 config.yaml (the paper's experiments) with pooling chn_attn_stat, as
    spk_embed_extract / stage 3 load it: the C2D-ST pooling, not ESPnet's."""
    from espnet2.tasks.spk import SpeakerTask

    legacy, stock = _pooling_classes()
    path = _experiment_config(tmp_path, pooling="chn_attn_stat", version="202402")
    model, args = SpeakerTask.build_model_from_file(str(path), None, "cpu")
    assert isinstance(model.pooling, legacy) and not isinstance(model.pooling, stock)
    assert args.pooling == "chn_attn_stat"  # the caller's args are not changed


@pytest.mark.parametrize("version", ["202612.post1", "202409", None])
def test_build_model_refuses_later_chn_attn_stat(tmp_path, version):
    """chn_attn_stat with this ESPnet's version (a conf trained by spk.sh, or a config.yaml
    written now) or without one is ESPnet's changed pooling: refused for C2D-ST."""
    from espnet2.tasks.spk import SpeakerTask

    path = _experiment_config(tmp_path, pooling="chn_attn_stat", version=version)
    with pytest.raises(ValueError, match="chn_attn_stat_legacy"):
        SpeakerTask.build_model_from_file(str(path), None, "cpu")


def test_build_model_other_encoder_untouched():
    import argparse

    from c2dst.espnet import c2dst_pooling_args

    args = argparse.Namespace(encoder="ecapa_tdnn", pooling="chn_attn_stat",
                              version="202612.post1")
    assert c2dst_pooling_args(args) is args
    legacy = argparse.Namespace(encoder="redimnat1_encoder", pooling="chn_attn_stat_legacy",
                                version="202612.post1")
    assert c2dst_pooling_args(legacy) is legacy


@pytest.mark.parametrize("conf", ["record", "recipe_chn_attn_stat"])
def test_make_config_refuses_chn_attn_stat(tmp_path, monkeypatch, conf):
    """make_config writes this ESPnet's version, so pooling chn_attn_stat (the record
    configs/c2dst_lmft.yaml) is refused before the model is built or a file written."""
    from espnet2.tasks.spk import SpeakerTask

    from c2dst.espnet import make_config as mc

    if conf == "record":
        path = RECORD_LMFT
    else:
        path = tmp_path / "conf.yaml"
        with open(RECIPE_LMFT) as f:
            path.write_text(f.read().replace("pooling: chn_attn_stat_legacy",
                                             "pooling: chn_attn_stat"))

    def reached(cls, args):
        raise AssertionError("build_model reached")

    monkeypatch.setattr(SpeakerTask, "build_model", classmethod(reached))
    out = tmp_path / "out" / "config.yaml"
    with pytest.raises(ValueError, match="chn_attn_stat_legacy"):
        mc.main(["--conf", str(path), "--output", str(out)])
    assert not out.exists()


# --------------------------------------------------------------------------- #
# extraction launcher: checks before the extraction
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """config.yaml, matching random weights and a wav.scp with one wav."""
    soundfile = pytest.importorskip("soundfile")
    from c2dst import C2DST

    tmp = tmp_path_factory.mktemp("exp")
    config = _experiment_config(tmp)
    torch.manual_seed(0)
    state = C2DST.from_config(str(config)).state_dict()
    torch.save(state, tmp / "good.pth")
    torch.save({"model": state, "epoch": 1}, tmp / "checkpoint.pth")
    torch.save({f"module.{k}": v for k, v in state.items()}, tmp / "ddp.pth")
    torch.save(dict(list(state.items())[1:]), tmp / "missing.pth")
    (tmp / "list").mkdir()
    wav = np.random.default_rng(0).standard_normal(16000) * 0.1
    soundfile.write(tmp / "list" / "u1.wav", wav, 16000)
    (tmp / "list" / "wav.scp").write_text(f"u1 {tmp}/list/u1.wav\n")
    return tmp


def _launch(exp, model, out):
    from c2dst.espnet import spk_embed_extract

    scp = f"{exp}/list/wav.scp"
    spk_embed_extract.main([
        "--config", os.path.join(ROOT, "recipes", "espnet", "conf", "decode_full.yaml"),
        "--spk_train_config", f"{exp}/config.yaml", "--spk_model_file", f"{exp}/{model}",
        "--data_path_and_name_and_type", f"{scp},speech,sound", "--shape_file", scp,
        "--valid_batch_type", "unsorted", "--fold_length", "120000",
        "--output_dir", str(out), "--use_preprocessor", "true", "--ngpu", "0"])


def test_launcher_extracts(experiment, tmp_path):
    out = tmp_path / "out"
    _launch(experiment, "good.pth", out)
    assert sorted(os.listdir(out)) == ["list_embeddings.npz"]
    assert list(np.load(out / "list_embeddings.npz")) == ["u1"]
    _launch(experiment, "good.pth", out)  # a finished run does not block the next one


@pytest.mark.parametrize("model", ["checkpoint.pth", "ddp.pth", "missing.pth"])
def test_launcher_refuses_weights_that_do_not_load(experiment, tmp_path, model):
    with pytest.raises(SystemExit, match=f"{model} does not load strictly"):
        _launch(experiment, model, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_launcher_refuses_unmerged_embeddings(experiment, tmp_path):
    np.savez(tmp_path / "embeddings1.npz", old=np.zeros(3))
    with pytest.raises(SystemExit, match="already holds embeddings1.npz"):
        _launch(experiment, "good.pth", tmp_path)
    assert os.listdir(tmp_path) == ["embeddings1.npz"]


@pytest.mark.parametrize("name", ["run[1]", "run*", "run?"])
def test_launcher_refuses_glob_characters_in_output_dir(experiment, tmp_path, name):
    """ESPnet globs output_dir + "/embeddings*.npz": run[1] would merge and delete run1's."""
    other = tmp_path / "run1"
    other.mkdir()
    np.savez(other / "embeddings0.npz", old=np.zeros(3))
    with pytest.raises(SystemExit, match="reads it as a pattern"):
        _launch(experiment, "good.pth", tmp_path / name)
    assert os.listdir(other) == ["embeddings0.npz"] and os.listdir(tmp_path) == ["run1"]


@pytest.mark.parametrize("over", [
    {"loss": "aamsoftmax", "loss_conf": {"margin": 0.3, "scale": 15}},
    {"pooling": "mean", "pooling_conf": {}}], ids=["aamsoftmax", "mean"])
def test_launcher_accepts_espnet_parts(experiment, tmp_path, over):
    """The C2D-ST encoder with ESPnet's own loss or pooling, trained by spk_train."""
    from espnet2.tasks.spk import SpeakerTask

    config = _experiment_config(tmp_path, **over)
    model, _ = SpeakerTask.build_model_from_file(str(config), None, "cpu")
    state = model.state_dict()
    torch.save(state, tmp_path / "good.pth")
    torch.save(dict(list(state.items())[1:]), tmp_path / "missing.pth")
    torch.save({f"module.{k}": v for k, v in state.items()}, tmp_path / "ddp.pth")
    shutil.copytree(experiment / "list", tmp_path / "list")
    _launch(tmp_path, "good.pth", tmp_path / "out")
    assert os.listdir(tmp_path / "out") == ["list_embeddings.npz"]
    for bad in ("missing.pth", "ddp.pth"):
        with pytest.raises(SystemExit, match=f"{bad} does not load strictly"):
            _launch(tmp_path, bad, tmp_path / "out2")


def test_launcher_checks_only_the_c2dst_encoder(tmp_path):
    from c2dst.espnet.spk_embed_extract import _check_inputs

    (tmp_path / "config.yaml").write_text("encoder: ecapa_tdnn\n")
    _check_inputs(SimpleNamespace(output_dir=str(tmp_path), spk_train_config=None,
                                  spk_model_file=f"{tmp_path}/none.pth"))


def test_launcher_check_ignores_the_case_of_the_encoder_name(tmp_path):
    from c2dst.espnet.spk_embed_extract import _check_inputs

    (tmp_path / "config.yaml").write_text("encoder: RedimNAT1_Encoder\n")
    with pytest.raises(SystemExit, match="none.pth does not load strictly"):
        _check_inputs(SimpleNamespace(output_dir=str(tmp_path), spk_train_config=None,
                                      spk_model_file=f"{tmp_path}/none.pth"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
