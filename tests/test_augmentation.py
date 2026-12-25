"""RIR and noise augmentation of both plugins (c2dst.espnet.preprocessor and
c2dst.wespeaker.augment) against values computed here.  CPU; the ESPnet cases need ESPnet."""
import random
import sys

import numpy as np
import pytest
import torch

soundfile = pytest.importorskip("soundfile")

N = 800  # samples of a crop


@pytest.fixture(params=["espnet", "wespeaker"])
def augment(request, tmp_path):
    """run(x, times, rirs, rir_prob, noise, noise_prob) -> array (times, N): the crop x
    augmented ``times`` times.  rirs: list of arrays; noise: [(weight, list of arrays,
    [min_num, max_num], [min_snr, max_snr]), ...]."""
    def scp(name, waves):
        lines = []
        for i, wave in enumerate(waves):
            path = tmp_path / f"{name}{i}.wav"
            soundfile.write(path, wave, 16000, subtype="DOUBLE")
            lines.append(f"{path}\n" if i == 1 else f"{name}{i} {path}\n")  # both are allowed
        (tmp_path / f"{name}.scp").write_text("".join(lines))
        return str(tmp_path / f"{name}.scp")

    def run(x, times=1, rirs=None, rir_prob=None, noise=None, noise_prob=None):
        conf = dict(rir_apply_prob=0.0, noise_apply_prob=0.0)
        if rirs is not None:
            conf.update(rir_scp=scp("rir", rirs), rir_apply_prob=rir_prob or 1.0)
        if noise is not None:
            conf.update(noise_apply_prob=noise_prob or 1.0,
                        noise_info=[[w, scp(f"noise{i}-", waves), num, snr]
                                    for i, (w, waves, num, snr) in enumerate(noise)])
        random.seed(0)
        np.random.seed(0)
        if request.param == "wespeaker":
            from c2dst.wespeaker.augment import EspnetAugment, espnet_augment

            crops = ({"wav": torch.from_numpy(x.astype(np.float32))[None]} for _ in range(times))
            return np.stack([s["wav"][0].numpy().astype(np.float64)
                             for s in espnet_augment(crops, EspnetAugment(**conf))])
        pytest.importorskip("espnet2")
        from c2dst.espnet.preprocessor import SpkPreprocessorFull

        (tmp_path / "spk2utt").write_text("a u1\n")
        p = SpkPreprocessorFull(train=True, target_duration=N / 16000,
                                spk2utt=str(tmp_path / "spk2utt"), **conf)
        return np.stack([p("u", {"speech": x.astype(np.float32)})["speech"]
                         for _ in range(times)])

    return run


def _power(x):
    return np.mean(x ** 2)


def _tone(k, amplitude=1.0):
    """k periods in the crop: tones of different k are orthogonal."""
    return amplitude * np.sin(2 * np.pi * k * np.arange(N) / N)


def _gain(speech, noise, snr):
    """Factor that puts ``noise`` at ``snr`` dB below ``speech``; both powers + 1e-4."""
    return np.sqrt((_power(speech) + 1e-4) / (_power(noise) + 1e-4) / 10 ** (snr / 10))


def _amounts(added, noises):
    """(times, noises): how much of each of the orthogonal noises was added; nothing else was."""
    noises = np.stack(noises)
    amounts = added @ noises.T / (noises ** 2).sum(1)
    np.testing.assert_allclose(amounts @ noises, added, atol=1e-5)
    return amounts


def test_rir_values(augment):
    x = np.random.default_rng(0).standard_normal(N).astype(np.float32)
    h = np.array([0.0, 0.0, 1.5, -0.6, 0.0, 0.3])
    want = np.convolve(x.astype(np.float64), h)[:N] / np.sqrt((h ** 2).sum())
    np.testing.assert_allclose(augment(x, rirs=[h])[0], want, atol=1e-5)


def test_noise_level_is_that_of_the_reverberated_speech(augment):
    x, h, noise = _tone(5), np.ones(16), np.random.default_rng(0).standard_normal(N)
    reverberated = np.convolve(x, h)[:N] / 4  # ||h|| = 4
    assert _power(reverberated) > 10 * _power(x)
    got = augment(x, rirs=[h], noise=[(1.0, [noise], [1, 1], [7, 7])])[0]
    np.testing.assert_allclose(got - reverberated, _gain(reverberated, noise, 7) * noise,
                               atol=1e-5)


@pytest.mark.parametrize("speech,noise", [(0.01, 1.0), (1.0, 0.01)])
def test_noise_level_of_quiet_signals(augment, speech, noise):
    """Powers of 5e-5, where the 1e-4 added to each power counts."""
    x, n = _tone(3, speech), _tone(10, noise)
    added = augment(x, noise=[(1.0, [n], [1, 1], [5, 5])])[0] - x
    np.testing.assert_allclose(added, _gain(x, n, 5) * n, rtol=0, atol=1e-6)


def test_short_noise_is_repeated(augment):
    x, n = _tone(3), np.random.default_rng(0).standard_normal(300)
    added = augment(x, noise=[(1.0, [n], [1, 1], [5, 5])])[0] - x
    n = np.resize(n, N)
    np.testing.assert_allclose(added, _gain(x, n, 5) * n, atol=1e-5)


@pytest.mark.parametrize("num,snr", [([2, 1], [0, 5]), ([1, 1], [5, 0])])
def test_reversed_ranges_stop(augment, num, snr):
    with pytest.raises(AssertionError):
        augment(_tone(3), noise=[(1.0, [_tone(10)], num, snr)])


@pytest.mark.parametrize("num", [(3, 3), (1, 3)])
def test_number_of_noises(augment, num):
    """min to max files of the list, each at the SNR of the list whatever its own level."""
    x = _tone(3, 2.0)
    noises = [_tone(10 + i, 0.5 + i) for i in range(4)]
    out = augment(x, 60, noise=[(1.0, noises, list(num), [5, 5])])
    counts = _amounts(out - x, noises) / [_gain(x, n, 5) for n in noises]
    np.testing.assert_allclose(counts, counts.round(), atol=1e-4)
    assert set(counts.round().sum(1)) == set(range(num[0], num[1] + 1))
    assert (counts.round() > 0).any(0).all()  # every file of the list is used


def test_every_rir_of_the_list_is_used(augment):
    x = np.random.default_rng(0).standard_normal(N).astype(np.float32)
    out = augment(x, 40, rirs=[np.eye(4)[i] for i in range(1, 4)])  # delays of 1 to 3 samples
    delays = [next(d for d in range(4) if np.allclose(y[d:], x[:N - d], atol=1e-5)) for y in out]
    assert set(delays) == {1, 2, 3}


def test_apply_probabilities(augment):
    x, noise = np.zeros(N), np.zeros(N)
    x[0], noise[N // 2:] = 1.0, 1.0
    out = augment(x, 4000, rirs=[np.array([0.0, 1.0])], rir_prob=0.2,  # x[0] moves to out[1]
                  noise=[(1.0, [noise], [1, 1], [0, 0])], noise_prob=0.7)
    rir, noisy = np.abs(out[:, 1]) > 0.5, np.abs(out[:, -1]) > 1e-3
    assert rir.mean() == pytest.approx(0.2, abs=0.03)
    assert noisy.mean() == pytest.approx(0.7, abs=0.03)
    assert (rir & noisy).mean() == pytest.approx(0.2 * 0.7, abs=0.03)


def test_noise_categories(augment):
    """One category per utterance, drawn by weight, with its own files, number and SNRs."""
    x, noises = _tone(3), [_tone(10), _tone(11), _tone(12)]
    out = augment(x, 600, noise=[(0.0, noises[:1], [1, 1], [0, 0]),
                                 (1.0, noises[1:2], [1, 1], [0, 10]),
                                 (3.0, noises[2:], [2, 2], [10, 12])])
    never, a, b = _amounts(out - x, noises).T
    assert np.abs(never).max() < 1e-5
    a, b = a[a > 1e-5], b[b > 1e-5]
    assert len(a) + len(b) == 600
    assert len(b) / 600 == pytest.approx(0.75, abs=0.06)
    snr = -20 * np.log10(a)  # x and the noises have the same power
    assert -0.01 < snr.min() < 1 and 9 < snr.max() < 10.01
    low, high = 2 * 10 ** (-12 / 20), 2 * 10 ** (-10 / 20)  # the two noises of an utterance
    assert low - 1e-3 < b.min() < b.max() < high + 1e-3
    assert b.max() - b.min() > (high - low) / 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
