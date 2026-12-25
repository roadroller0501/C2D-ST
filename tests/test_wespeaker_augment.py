"""c2dst.wespeaker.augment: the fixed-length crop stage pickles (spawn workers),
augmentation lists are checked at construction, crops and noise offsets are random and the
noise has the SNR of the list, and wrap_dataset adds both stages to WeSpeaker's Dataset.
CPU; needs WeSpeaker."""
import json
import os
import pickle
import random
import sys

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("wespeaker")
soundfile = pytest.importorskip("soundfile")

from c2dst.wespeaker.augment import (  # noqa: E402
    EspnetAugment,
    espnet_augment,
    fixed_random_chunk,
    wrap_dataset,
)

PRETRAIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "recipes/wespeaker/conf/c2dst_pretrain.yaml")


def test_fixed_random_chunk_pickles():
    import wespeaker.dataset.processor as processor

    f = fixed_random_chunk(48000)
    g = pickle.loads(pickle.dumps(f))
    assert g.keywords["chunk_samples"] == 48000
    assert g.keywords["orig"] is processor.random_chunk


def test_lists_required_when_prob_positive(tmp_path):
    empty = tmp_path / "empty.scp"
    empty.write_text("")
    one = tmp_path / "one.scp"
    one.write_text("a /x.wav\n\n/y.wav\n")
    with pytest.raises(ValueError):
        EspnetAugment(rir_scp=None, rir_apply_prob=0.5)
    with pytest.raises(ValueError):
        EspnetAugment(rir_scp=str(empty), rir_apply_prob=0.5)
    with pytest.raises(ValueError):
        EspnetAugment(noise_apply_prob=0.5, noise_info=[])
    with pytest.raises(ValueError):
        EspnetAugment(noise_apply_prob=0.5, noise_info=[[1.0, str(empty), [1, 1], [0, 5]]])
    a = EspnetAugment(rir_scp=str(one), rir_apply_prob=0.5, noise_apply_prob=0.5,
                      noise_info=[[1.0, str(one), [1, 1], [0, 5]]])
    assert a.active and a.rirs == ["/x.wav", "/y.wav"]
    assert EspnetAugment(noise_apply_prob=0.5,  # one of the two is enough
                         noise_info=[[1.0, str(one), [1, 1], [0, 5]]]).active
    # probability 0: lists are not read
    assert not EspnetAugment(rir_scp="/missing.scp", rir_apply_prob=0.0).active


def _noise_augment(tmp_path, snr, noise_samples):
    noise = np.random.default_rng(1).standard_normal(noise_samples) * 0.2
    soundfile.write(tmp_path / "n.wav", noise, 16000, subtype="DOUBLE")
    (tmp_path / "n.scp").write_text(f"n {tmp_path}/n.wav\n")
    return noise, EspnetAugment(noise_apply_prob=1.0,
                                noise_info=[[1.0, str(tmp_path / "n.scp"), [1, 1], [snr, snr]]])


@pytest.mark.parametrize("noise_samples", [1000, 4000, 9000])
def test_noise_snr(tmp_path, noise_samples):
    """Power of the speech over that of what was added: the SNR of the list, for noise files
    shorter than, as long as and longer than the crop."""
    speech = np.random.default_rng(0).standard_normal(4000)
    _, aug = _noise_augment(tmp_path, 7.0, noise_samples)
    added = aug(speech, np.random.default_rng(2)) - speech
    # 0.02 dB: the 1e-4 that the code adds to both powers
    assert 10 * np.log10(np.mean(speech ** 2) / np.mean(added ** 2)) == pytest.approx(7, abs=0.02)


def test_random_noise_offsets(tmp_path):
    noise, aug = _noise_augment(tmp_path, 0.0, 5000)
    speech, rng = np.random.default_rng(0).standard_normal(1000), np.random.default_rng(2)
    starts = [np.argmax(np.correlate(noise, aug(speech, rng) - speech)) for _ in range(50)]
    assert min(starts) < 1000 and max(starts) > 3000  # of 0 to 4000


def test_random_crops():
    data = ({"key": "u", "wav": torch.arange(5000.0)[None]} for _ in range(200))
    random.seed(0)
    starts = []
    for sample in fixed_random_chunk(1000)(data, 4000, "raw"):  # 1000 replaces the 4000
        wav = sample["wav"][0]
        assert torch.equal(wav, torch.arange(1000.0) + wav[0])
        starts.append(wav[0].item())
    assert min(starts) < 400 and max(starts) > 3600  # of 0 to 4000


def test_random_draws_differ_between_seeds(tmp_path):
    """WeSpeaker seeds python's random per worker, rank and epoch."""
    _, aug = _noise_augment(tmp_path, 0.0, 5000)

    def draw(seed):
        random.seed(seed)
        crops = ({"wav": torch.ones(1, 1000)} for _ in range(3))
        return torch.cat([s["wav"] for s in espnet_augment(crops, aug)])

    a = draw(0)
    assert torch.equal(a, draw(0)) and not torch.equal(a, draw(1))
    assert not torch.equal(a[0], a[1])


def test_crop_of_features_keeps_wespeakers_length():
    out, = fixed_random_chunk(1000)([{"key": "u", "feat": torch.zeros(50, 2)}], 10, "feat")
    assert out["feat"].shape == (10, 2)


# --------------------------------------------------------------------------- #
# wrap_dataset
# --------------------------------------------------------------------------- #
@pytest.fixture
def recipe(tmp_path):
    """dataset_args of the pretraining conf with lists of one RIR and one noise, a raw list
    of two utterances and their samples."""
    with open(PRETRAIN) as f:
        conf = yaml.safe_load(f)["dataset_args"]
    rir = np.array([0.0, 0.8, -0.3])
    soundfile.write(tmp_path / "r.wav", rir, 16000, subtype="DOUBLE")
    (tmp_path / "r.scp").write_text(f"r {tmp_path}/r.wav\n")
    soundfile.write(tmp_path / "n.wav", np.ones(1000) * 0.1, 16000, subtype="DOUBLE")
    (tmp_path / "n.scp").write_text(f"n {tmp_path}/n.wav\n")
    aug = conf["espnet_aug"]
    aug["rir_scp"] = str(tmp_path / "r.scp")
    aug["noise_info"] = [[w, str(tmp_path / "n.scp"), *r] for w, _, *r in aug["noise_info"]]
    wavs, lines = {}, []
    for i in range(2):
        wavs[f"u{i}"] = (np.random.default_rng(i).standard_normal(2400) * 0.1).astype(np.float32)
        soundfile.write(tmp_path / f"u{i}.wav", wavs[f"u{i}"], 16000, subtype="FLOAT")
        lines.append(json.dumps({"key": f"u{i}", "wav": f"{tmp_path}/u{i}.wav", "spk": f"s{i}"}))
    (tmp_path / "raw.list").write_text("\n".join(lines) + "\n")

    def samples(whole_utt=False, **over):
        import wespeaker.dataset.dataset as wds

        ds = wrap_dataset(wds.Dataset)("raw", str(tmp_path / "raw.list"), dict(conf, **over),
                                       {"s0": 0, "s1": 1}, whole_utt=whole_utt,
                                       repeat_dataset=False)
        return list(ds)

    return samples, conf, wavs, rir


def test_dataset_of_the_recipe_is_augmented(recipe, monkeypatch):
    """Every crop of the pretraining conf goes through EspnetAugment."""
    samples, conf, _, _ = recipe
    monkeypatch.setattr(EspnetAugment, "__call__", lambda self, wav, rng: np.full(wav.shape, 7.0))
    out = samples()
    assert len(out) == 6  # speeds 1.0, 0.9 and 1.1
    for s in out:
        assert torch.equal(s["wav"], torch.full((1, conf["chunk_samples"]), 7.0))


def test_dataset_values_with_a_rir(recipe):
    samples, conf, wavs, rir = recipe
    out = samples(speed_perturb=False, chunk_samples=2400,
                  espnet_aug=dict(conf["espnet_aug"], rir_apply_prob=1.0, noise_apply_prob=0.0))
    assert sorted(s["key"] for s in out) == ["u0", "u1"]
    for s in out:
        want = np.convolve(wavs[s["key"]], rir)[:2400] / np.sqrt((rir ** 2).sum())
        assert s["wav"].dtype == torch.float32
        np.testing.assert_allclose(s["wav"].numpy(), want[None], atol=1e-6)


def test_dataset_lengths(recipe):
    """chunk_samples; without it WeSpeaker's own (num_frms - 1) * 10 + 25 ms; the whole
    utterance with whole_utt."""
    samples, _, wavs, _ = recipe
    plain = dict(speed_perturb=False, espnet_aug=None, num_frms=5)
    for chunk, length in ((800, 800), (None, 1040)):
        assert {s["wav"].shape for s in samples(chunk_samples=chunk, **plain)} == {(1, length)}
    for s in samples(whole_utt=True, chunk_samples=800, **plain):
        np.testing.assert_allclose(s["wav"].numpy(), wavs[s["key"]][None], atol=1e-7)


def test_wrap_dataset_calls_the_original(recipe):
    """All arguments are passed on, and random_chunk is replaced during the call only."""
    import wespeaker.dataset.processor as processor

    orig, seen = processor.random_chunk, []

    def dataset(*args, **kwargs):
        seen.append((args, kwargs, processor.random_chunk))
        if len(seen) == 2:
            raise RuntimeError("no list")
        return []

    conf = {"chunk_samples": 800, "aug_prob": 0.5}
    kwargs = dict(whole_utt=False, reverb_lmdb_file="r", noise_lmdb_file="n", repeat_dataset=False)
    wrapped = wrap_dataset(dataset)
    wrapped("raw", "l", conf, {"s": 0}, **kwargs)
    assert processor.random_chunk is orig
    with pytest.raises(RuntimeError, match="no list"):
        wrapped("raw", "l", conf, {"s": 0}, **kwargs)
    assert processor.random_chunk is orig
    args, got, during = seen[0]
    assert args == ("raw", "l", conf, {"s": 0}) and got == kwargs
    assert during.keywords["chunk_samples"] == 800
    wrapped("raw", "l", conf, {"s": 0}, **dict(kwargs, whole_utt=True))
    assert seen[2][2] is orig


def test_wrap_dataset_refuses(recipe):
    _, conf, _, _ = recipe
    wrapped = wrap_dataset(lambda *a, **k: [])
    lmdb = dict(reverb_lmdb_file="r", noise_lmdb_file="n")
    no_prob = {k: v for k, v in conf.items() if k != "aug_prob"}  # WeSpeaker's default is 0.6
    for both in (dict(conf, aug_prob=0.1), no_prob):
        with pytest.raises(ValueError, match="both on"):
            wrapped("raw", "l", both, {}, **lmdb)
        wrapped("raw", "l", both, {})  # no lmdb files: WeSpeaker adds nothing
    wrapped("raw", "l", conf, {}, **lmdb)  # aug_prob 0
    no_frontend = {k: v for k, v in conf.items() if k != "frontend"}  # the default is fbank
    for fbank in (dict(conf, frontend="fbank"), no_frontend):
        with pytest.raises(ValueError, match="needs a waveform frontend"):
            wrapped("raw", "l", fbank, {})
    wrapped("feat", "l", dict(conf, frontend="fbank"), {})  # features are not augmented


def test_spawn_worker_speed_perturb(tmp_path):
    """A spawn-context DataLoader worker imports torchaudio afresh (no sox_effects
    with torchaudio >= 2.9); the pipeline must install the shim itself."""
    import wespeaker.dataset.dataset as wds

    lines = []
    for i in range(4):
        path = tmp_path / f"u{i}.wav"
        soundfile.write(path, np.random.RandomState(i).randn(16000).astype(np.float32) * 0.1,
                        16000)
        lines.append(json.dumps({"key": f"u{i}", "wav": str(path), "spk": f"s{i % 2}"}))
    data_list = tmp_path / "raw.list"
    data_list.write_text("\n".join(lines) + "\n")
    configs = {"shuffle": False, "filter": False, "resample_rate": 16000,
               "speed_perturb": True, "speed_perturb_mode": "expanded",
               "chunk_samples": 8000, "num_frms": 50, "aug_prob": 0.0,
               "frontend": "melspec_torch_fix", "melspec_torch_fix_args": {}}
    ds = wrap_dataset(wds.Dataset)("raw", str(data_list), configs, {"s0": 0, "s1": 1},
                                   repeat_dataset=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=1,
                                     multiprocessing_context="spawn")
    samples = list(dl)
    assert len(samples) == 12  # 4 utterances x speeds 1.0 / 0.9 / 1.1
    assert sorted({int(s["label"]) for s in samples}) == [0, 1, 2, 3, 4, 5]
    assert all(s["wav"].shape[-1] == 8000 for s in samples)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
