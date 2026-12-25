"""Weights that the WeSpeaker launchers refuse or load, with WeSpeaker's own
load_checkpoint, and the parameter groups of the optimizer.  CPU; needs WeSpeaker."""
import json
import os
import runpy
import sys

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("wespeaker")
pytest.importorskip("fire")
soundfile = pytest.importorskip("soundfile")

from c2dst.wespeaker import train as c2train  # noqa: E402
from c2dst.wespeaker.convert_espnet import build_wespeaker_model, convert_state_dict  # noqa: E402

c2train.patch()
load = c2train._train.load_checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 4  # speakers


def _config():
    with open(os.path.join(ROOT, "recipes/wespeaker/conf/c2dst_infer.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model_args"]["encoder_conf"]["num_blocks_1d"] = 1
    return cfg


def _model(num_class=None, seed=0):
    torch.manual_seed(seed)
    return build_wespeaker_model(_config(), num_class)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ckpt")
    state = _model(3 * N).state_dict()  # speed-perturbed head
    bare = {k: v for k, v in state.items() if not k.startswith("projection.")}
    espnet = {k.replace("projection.", "loss."): v for k, v in state.items()}
    out = {
        "pretrained": state, "bare": bare, "espnet": espnet,
        "converted_without_num_class": convert_state_dict(espnet),
        "converted": convert_state_dict(espnet, N),
        "wrapped": {"model": state, "epoch": 1},
        "ddp": {f"module.{k}": v for k, v in state.items()},
        "missing": dict(list(state.items())[1:]),
        "empty": {}, "empty_state_dict": {"state_dict": {}},
        "extra": dict(bare, **{"encoder.other.weight": torch.zeros(1)}),
    }
    for name, value in out.items():
        torch.save(value, tmp / f"{name}.pt")
    return tmp, state


def _equal(model, state, rows=None):
    got = model.state_dict()
    for k, v in got.items():
        want = state[k][:rows] if k == "projection.weight" else state[k]
        assert torch.equal(v, want), k


@pytest.mark.parametrize("name,msg", [
    ("bare", r"lacks 2 of the \d+ tensors .*projection.*--num_class.*--model_init.*new --exp_dir"),
    ("converted_without_num_class", r"lacks 2 of the \d+ tensors .*projection.*--num_class"),
    ("espnet", r"lacks 2 of the \d+ tensors .*projection.*--num_class"),
    ("wrapped", "not a state_dict of tensors"),
    ("ddp", "remove that prefix"),
    ("missing", r"lacks 1 of the \d+ tensors"),
])
def test_checkpoint_refused(files, name, msg):
    path = files[0] / f"{name}.pt"
    with pytest.raises(ValueError, match=msg) as e:
        load(_model(N, seed=1), str(path))
    assert str(path) in str(e.value)


@pytest.mark.parametrize("name", ["empty", "empty_state_dict"])
def test_empty_file_refused(files, name):
    for model in (_model(N), _model()):  # --checkpoint; --model_path and model_init
        n = len(model.state_dict())
        with pytest.raises(ValueError, match=f"lacks {n} of the {n} tensors") as e:
            load(model, str(files[0] / f"{name}.pt"))
        assert "module." not in str(e.value) and "--checkpoint" not in str(e.value)


def test_lmft_start_takes_the_first_rows(files):
    tmp, state = files
    for name in ("pretrained", "converted"):
        model = _model(N, seed=1)
        load(model, str(tmp / f"{name}.pt"))
        _equal(model, state, N)


def test_resume(files, tmp_path):
    model = _model(N, seed=2)
    path = str(tmp_path / "model_1.pt")
    c2train._train.save_checkpoint(model, path)
    again = _model(N, seed=1)
    load(again, path)
    _equal(again, model.state_dict())


@pytest.mark.parametrize("name", ["pretrained", "bare", "espnet"])
def test_model_init_needs_no_head(files, name):
    """wespeaker/bin/train.py loads model_init before it adds the projection."""
    tmp, state = files
    model = _model(seed=1)
    load(model, str(tmp / f"{name}.pt"))
    _equal(model, state)


def test_other_models_load_as_in_wespeaker(tmp_path):
    model = torch.nn.Linear(2, 2)
    torch.save({"weight": torch.ones(2, 2)}, tmp_path / "w.pt")  # no bias
    load(model, str(tmp_path / "w.pt"))
    assert torch.equal(model.weight, torch.ones(2, 2))


def test_parameter_groups():
    """No weight decay on biases, norms, relative position biases, LayerScale, aggregation
    weights and the bias of the head, for the model that WeSpeaker builds."""
    with open(os.path.join(ROOT, "recipes/wespeaker/conf/c2dst_infer.yaml")) as f:
        model = build_wespeaker_model(yaml.safe_load(f), N)
    optimizer = torch.optim.C2DSTAdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    got = {g["weight_decay"]: {id(p) for p in g["params"]} for g in optimizer.param_groups}
    # what decays: matrices and kernels, without the biases and weights that have several axes
    want = {id(p) for n, p in model.named_parameters()
            if p.ndim > 1 and not n.endswith((".rpb", ".w", "projection.bias"))}
    assert got[0.05] == want
    assert (len(got[0.05]), len(got[0.0])) == (129, 299)


class _TorchOnCpu:
    """``torch`` for wespeaker/bin/extract.py, which asks for torch.device("cuda")."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def device(self, name):
        return torch.device("cpu")


@pytest.fixture
def extract(files, tmp_path, monkeypatch):
    import kaldiio
    import wespeaker.bin.extract as wextract

    monkeypatch.setattr(wextract, "torch", _TorchOnCpu())
    wav = np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1
    soundfile.write(tmp_path / "u.wav", wav, 16000, subtype="FLOAT")
    (tmp_path / "raw.list").write_text(
        json.dumps({"key": "u", "wav": str(tmp_path / "u.wav"), "spk": "x"}) + "\n")
    (tmp_path / "conf.yaml").write_text(yaml.safe_dump(_config()))

    def run(name):
        ark = tmp_path / "out" / "xvector.ark"
        monkeypatch.setattr(sys, "argv", [
            "extract", "--config", str(tmp_path / "conf.yaml"),
            "--model_path", str(files[0] / f"{name}.pt"), "--data_type", "raw",
            "--data_list", str(tmp_path / "raw.list"), "--embed_ark", str(ark)])
        runpy.run_module("c2dst.wespeaker.extract", run_name="__main__")
        return dict(kaldiio.load_scp(str(ark)[:-3] + "scp"))["u"]

    return run, wav


@pytest.mark.parametrize("name", ["pretrained", "espnet", "bare"])
def test_extract(files, extract, name):
    run, wav = extract
    model = _model()
    model.eval()
    with torch.no_grad():
        want = model(model.frontend(torch.from_numpy(wav)[None])[0])[0].numpy()
    np.testing.assert_allclose(run(name), want, rtol=0, atol=1e-3 * np.abs(want).max())


@pytest.mark.parametrize("name,msg", [
    ("wrapped", "not a state_dict of tensors"), ("ddp", "remove that prefix"),
    ("missing", "lacks 1 of the"), ("extra", "has 1 tensors that the model lacks")])
def test_extract_refuses(extract, tmp_path, name, msg):
    with pytest.raises(ValueError, match=msg):
        extract[0](name)
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
