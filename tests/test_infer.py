"""python -m c2dst.infer on CPU with random weights: the printed cosine, --output, audio
that is not 16 kHz mono, a wrong number of files."""
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("soundfile")

from c2dst import infer  # noqa: E402
from c2dst.model import C2DST  # noqa: E402


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Random weights, two 16 kHz mono files and an 8 kHz stereo one (0.5 s each)."""
    import soundfile

    d = tmp_path_factory.mktemp("infer")
    torch.manual_seed(0)
    torch.save(C2DST.from_config(None).state_dict(), d / "w.pth")
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        soundfile.write(d / f"{name}.wav", 0.1 * rng.standard_normal(8000), 16000)
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(4000) / 8000)
    soundfile.write(d / "stereo8k.wav", np.stack([tone, 0 * tone], 1), 8000, subtype="FLOAT")
    return d


def _embed(d, name):
    model = C2DST.from_pretrained(str(d / "w.pth")).eval()
    with torch.no_grad():
        return model(infer.load_audio(str(d / name)))[0]


@pytest.mark.parametrize("extra", [[], ["--output", ""]], ids=["no-output", "empty-output"])
def test_two_files_print_their_cosine(files, capsys, extra):
    infer.main(["--ckpt", str(files / "w.pth"), "--device", "cpu", *extra,
                str(files / "a.wav"), str(files / "b.wav")])
    a, b = _embed(files, "a.wav"), _embed(files, "b.wav")
    want = float(a @ b / (a.norm() * b.norm()))
    assert abs(want) < 0.9999  # not the score of a file with itself
    assert abs(float(capsys.readouterr().out) - want) < 1e-4


@pytest.mark.parametrize("names", [["a.wav"], ["a.wav", "b.wav", "stereo8k.wav"]], ids=len)
def test_output_holds_the_embeddings(files, tmp_path, names):
    wavs, out = [str(files / n) for n in names], tmp_path / "emb.npz"
    infer.main(["--ckpt", str(files / "w.pth"), "--device", "cpu", "--output", str(out), *wavs])
    emb = np.load(out)
    assert list(emb) == wavs
    for w, n in zip(wavs, names):
        assert emb[w].shape == (192,)
        np.testing.assert_allclose(emb[w], _embed(files, n).numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", ["emb", "emb.npz", "emb.v1"])
def test_message_names_the_file_written(files, tmp_path, capsys, name):
    infer.main(["--ckpt", str(files / "w.pth"), "--device", "cpu",
                "--output", str(tmp_path / name), str(files / "a.wav")])
    written, = tmp_path.iterdir()
    assert capsys.readouterr().out == f"wrote 1 embeddings to {written}\n"


def test_load_audio_mixes_down_and_resamples(files):
    wav = infer.load_audio(str(files / "stereo8k.wav"))
    assert wav.shape == (1, 8000) and wav.dtype == torch.float32
    want = 0.2 * torch.sin(2 * torch.pi * 440 * torch.arange(8000) / 16000)  # mean of the two
    assert (wav[0] - want)[200:-200].abs().max() < 2e-3  # without the filter's edges


@pytest.mark.parametrize("extra", [[], ["--output", ""]], ids=["no-output", "empty-output"])
@pytest.mark.parametrize("wavs", [["a.wav"], ["a.wav", "b.wav", "c.wav"]], ids=len)
def test_other_than_two_files_need_output(monkeypatch, capsys, wavs, extra):
    def load_model(*a):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(infer, "load_model", load_model)
    with pytest.raises(SystemExit) as e:
        infer.main(["--ckpt", "x.pth", *extra, *wavs])
    assert e.value.code == 2
    assert f"{len(wavs)} audio file(s) without --output" in capsys.readouterr().err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
