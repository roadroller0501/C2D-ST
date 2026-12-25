"""Frontend, pooling and loss values against the formulas, computed here with numpy.  CPU."""
import sys

import numpy as np
import pytest
import torch

from c2dst.nn.frontend import MelSpectrogramTorchFix
from c2dst.nn.loss import SphereFace2
from c2dst.nn.pooling import ChnAttnStatPooling, RawNet3Projector


# --------------------------------------------------------------------------- #
# frontend
# --------------------------------------------------------------------------- #
def _log_mel(x):
    """(samples,) -> (frames, 80): pre-emphasis 0.97, 25 / 10 ms Hamming frames, power
    spectrum, triangular HTK-Mel filters 20-7600 Hz, log(x + 1e-6), mean / std over time."""
    y = x - 0.97 * np.concatenate([x[1:2], x[:-1]])  # reflect padding before the first sample
    y = np.pad(y, 256, mode="reflect")
    window = np.zeros(512)
    window[56:456] = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(400) / 400)
    frames = np.stack([y[i:i + 512] for i in range(0, len(y) - 511, 160)])
    power = np.abs(np.fft.rfft(frames * window)) ** 2
    mel = np.linspace(2595 * np.log10(1 + 20 / 700), 2595 * np.log10(1 + 7600 / 700), 82)
    edges = 700 * (10 ** (mel / 2595) - 1)
    f = np.arange(257)[:, None] * 16000 / 512
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    bank = np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid)))
    z = np.log(power @ bank + 1e-6)
    return (z - z.mean(0)) / (z.std(0, ddof=1) + 1e-8)


def test_frontend_values():
    rng = np.random.default_rng(0)
    # from 1e-6 to 0.1, so that the 1e-6 in the log counts in the quiet frames
    x = rng.standard_normal(8000) * np.logspace(-6, -1, 8000)
    got, lengths = MelSpectrogramTorchFix()(torch.from_numpy(x.astype(np.float32))[None])
    want = _log_mel(x.astype(np.float32).astype(np.float64))
    assert got.shape == (1, 51, 80) and lengths.tolist() == [51]
    np.testing.assert_allclose(got[0].numpy(), want, rtol=0, atol=1e-3)


# --------------------------------------------------------------------------- #
# pooling
# --------------------------------------------------------------------------- #
def _pool(m, x):
    """(D, T) -> (2D,): softmax attention on x, its mean and its unbiased std over time, then
    weighted mean and std; both variances are clipped to 1e-4 and 1e4."""
    p = {k: v.double().numpy() for k, v in m.state_dict().items() if v.is_floating_point()}
    T = x.shape[1]
    mean = x.mean(1, keepdims=True)
    std = np.sqrt(np.clip(((x - mean) ** 2).sum(1, keepdims=True) / max(T - 1, 1), 1e-4, 1e4))
    h = np.concatenate([x, mean.repeat(T, 1), std.repeat(T, 1)])
    h = np.maximum(0, p["attention.0.weight"][..., 0] @ h + p["attention.0.bias"][:, None])
    h = (h - p["attention.2.running_mean"][:, None]) / np.sqrt(
        p["attention.2.running_var"][:, None] + 1e-5)
    h = p["attention.2.weight"][:, None] * h + p["attention.2.bias"][:, None]
    a = p["attention.3.weight"][..., 0] @ h + p["attention.3.bias"][:, None]
    w = np.exp(a) / np.exp(a).sum(1, keepdims=True)
    mu = (w * x).sum(1)
    return np.concatenate([mu, np.sqrt(np.clip((w * x ** 2).sum(1) - mu ** 2, 1e-4, 1e4))])


@pytest.fixture
def pooling():
    torch.manual_seed(0)
    return ChnAttnStatPooling(6).double().eval()


def test_pooling_values(pooling):
    """Without lengths, and with lengths, where the padding must not count."""
    x = np.random.default_rng(0).standard_normal((4, 6, 7)) * 3
    with torch.no_grad():
        got = pooling(torch.from_numpy(x))
        np.testing.assert_allclose(got, [_pool(pooling, u) for u in x], rtol=1e-9)
        lengths = [4, 7, 3, 1]
        got = pooling(torch.from_numpy(x), feat_lengths=torch.tensor(lengths))
    np.testing.assert_allclose(got, [_pool(pooling, u[:, :n]) for u, n in zip(x, lengths)],
                               rtol=1e-9)


def test_pooling_clips_the_variances(pooling):
    x = np.random.default_rng(0).standard_normal((1, 6, 7))
    x[0, 2] = 1.5  # no variance
    x[0, 4] *= 300  # variance far above 1e4
    with torch.no_grad():
        pooling.attention[3].weight.mul_(1e-3)  # weights that do not pick a single frame
        for lengths in (None, torch.tensor([7])):
            got = pooling(torch.from_numpy(x), feat_lengths=lengths)[0].numpy()
            np.testing.assert_allclose(got, _pool(pooling, x[0]), rtol=1e-9)
            np.testing.assert_allclose(got[[2, 6 + 2, 6 + 4]], [1.5, 0.01, 100], rtol=1e-9)


def test_pooling_full_lengths_equal_no_lengths(pooling):
    x = torch.from_numpy(np.random.default_rng(1).standard_normal((2, 6, 5)))
    with torch.no_grad():
        torch.testing.assert_close(pooling(x, feat_lengths=torch.tensor([5, 5])), pooling(x),
                                   rtol=1e-12, atol=0)


def test_projector_values():
    """Batch norm with the running statistics, then a linear layer."""
    torch.manual_seed(0)
    m = RawNet3Projector(6, 4).double()
    x = torch.from_numpy(np.random.default_rng(0).standard_normal((5, 6)))
    m(x * 3 + 1)  # training mode: moves the running statistics
    p = {k: v.double().numpy() for k, v in m.state_dict().items()}
    y = (x.numpy() - p["bn.running_mean"]) / np.sqrt(p["bn.running_var"] + 1e-5)
    want = y @ p["fc.weight"].T + p["fc.bias"]
    with torch.no_grad():
        np.testing.assert_allclose(m.eval()(x), want, rtol=1e-9)


# --------------------------------------------------------------------------- #
# SphereFace2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("jt", [False, True])
def test_sphereface2_values(jt):
    """lambda * log(1 + exp(-(s (g - m) + b))) for the speaker of the utterance,
    (1 - lambda) * log(1 + exp(s (g + m) + b)) for the others, g = 2 ((cos + 1) / 2)^t - 1;
    with jt the first N of the 3 N rows are used and trained."""
    N, s, m, lam, t, b = 4, 8.0, 0.3, 0.7, 3, 0.5
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((5, 6)), [2, 0, 3, 3, 1]
    w = rng.standard_normal((3 * N if jt else N, 6))
    want = 0.0
    for e, label in zip(x, y):
        for j in range(N):
            cos = e @ w[j] / np.linalg.norm(e) / np.linalg.norm(w[j])
            g = 2 * ((cos + 1) / 2) ** t - 1
            if j == label:
                want += lam * np.log1p(np.exp(-(s * (g - m) + b))) / len(y)
            else:
                want += (1 - lam) * np.log1p(np.exp(s * (g + m) + b)) / len(y)

    head = SphereFace2(6, N, scale=s, margin=m, lambda_=lam, t=t, jt=jt).double()
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(w))
        head.bias.fill_(b)
    loss = head(torch.from_numpy(x), torch.tensor(y))
    assert loss.item() == pytest.approx(want, rel=1e-9)
    loss.backward()
    norms = head.weight.grad.norm(dim=1)
    assert (norms[:N] > 0).all() and (norms[N:] == 0).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
