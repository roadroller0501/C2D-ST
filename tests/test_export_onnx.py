"""tools/export_onnx.py (CPU): the ONNX graph against PyTorch on random weights, graph
interface, no overwrite, what a failed run leaves."""
import contextlib
import copy
import errno
import importlib.util
import io
import os
import sys

import numpy as np
import pytest
import torch
import yaml

from c2dst.model import LMFT_CONFIG, C2DST
from c2dst.nn.attention import (
    AxialAttnStaticv1,
    GAttn1DStaticv1,
    NAttn1DDecayRpbv1,
    NAttn2DDecayRpbv1,
)
from c2dst.nn.frontend import MelSpectrogramTorchFix
from c2dst.nn.layers import LayerScale

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("export_onnx",
                                               os.path.join(ROOT, "tools/export_onnx.py"))
eo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eo)

EXTRA_LEN = 40  # attention frames: another value than the default config, and short
FRAMES = {12639: 39, 12640: 40, 12959: 40, 12960: 41}  # samples -> attention frames


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Weights with the SphereFace2 head and their config.  LayerScale starts at 1e-5, which
    would hide any error in the attention modules, and rpb / rpe start near 0: all are of
    order 1 here."""
    d = tmp_path_factory.mktemp("weights")
    cfg = dict(copy.deepcopy(LMFT_CONFIG), spk_num=4)
    cfg["encoder_conf"]["extra_len"] = EXTRA_LEN
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.manual_seed(0)
    model = C2DST.from_config(cfg, with_loss=True)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LayerScale):
                m.gamma.uniform_(0.5, 1.5)
            if isinstance(m, (NAttn1DDecayRpbv1, NAttn2DDecayRpbv1)):
                m.rpb.normal_()
                m.rpe.normal_()
            if isinstance(m, (GAttn1DStaticv1, AxialAttnStaticv1)):
                m.qkv.weight.mul_(5)  # attention weights that depend on the RoPE angles
    torch.save(model.state_dict(), d / "model.pth")
    return d


def _args(files, out):
    return ["--ckpt", str(files / "model.pth"), "--config", str(files / "config.yaml"),
            "--output", str(out)]


@pytest.fixture(scope="module")
def model(files):
    return eo.load_model(files / "model.pth", files / "config.yaml")


@contextlib.contextmanager
def _skip_without(links):
    """Skip when the temporary folder has no such links; any other error is raised."""
    try:
        yield
    except OSError as e:  # EINVAL: Windows
        if e.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS,
                           errno.EINVAL):
            raise
        pytest.skip(f"no {links} in pytest's temporary folder: {e}")


@pytest.fixture(scope="module")
def hard_links(tmp_path_factory):
    """For the tests that write a file: the exporter refuses a folder without hard links.
    Request it before a test replaces os.link."""
    d = tmp_path_factory.mktemp("links")
    (d / "a").touch()
    with _skip_without("hard links"):
        os.link(d / "a", d / "b")


@pytest.fixture(scope="module")
def exported(files, tmp_path_factory, hard_links):
    out = tmp_path_factory.mktemp("out") / "new" / "m.onnx"
    eo.main(_args(files, out))
    assert os.listdir(out.parent) == ["m.onnx"]
    return out


@pytest.fixture(scope="module")
def session(exported):
    return onnxruntime.InferenceSession(str(exported), providers=["CPUExecutionProvider"])


def _wav(batch, samples, seed=1):
    return 0.05 * torch.randn(batch, samples, generator=torch.Generator().manual_seed(seed))


def _embed(model, wav):
    with torch.no_grad():
        return model(wav).numpy()


def _difference(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


# --------------------------------------------------------------------------- #
# values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("batch,samples", [
    (1, 480), (1, 1000), (1, 5001), (2, 7000), *((1, n) for n in FRAMES), (2, 20000),
    (1, 48000)])
def test_same_embedding_as_pytorch(model, session, batch, samples):
    wav = _wav(batch, samples)
    got = session.run(None, {"speech": wav.numpy()})[0]
    assert got.shape == (batch, 192) and got.dtype == np.float32
    assert _difference(got, _embed(model, wav)) < 2e-5


def test_lengths_around_extra_len(model):
    with torch.no_grad():
        frames = {n: model.encoder(model.frontend(_wav(1, n))[0]).shape[-1] for n in FRAMES}
    assert frames == FRAMES and set(FRAMES.values()) == {EXTRA_LEN + i for i in (-1, 0, 1)}


def test_quiet_audio(model, session):
    """Mel power below the 1e-6 added in the logarithm: bands that hardly change over time."""
    wav = 3e-4 * _wav(1, 48000)
    assert _difference(session.run(None, {"speech": wav.numpy()})[0], _embed(model, wav)) < 2e-2


def _flip_rpb(m):
    m.rpb.data = m.rpb.data.flip(tuple(range(1, m.rpb.dim())))


def _drop_rpe(m):
    m.rpe.data.zero_()


def _drop_mask(m):
    m.extend_mask = lambda attn: setattr(m, "mask", torch.ones(1, dtype=torch.int32))


def _drop_ntk(m):
    m.extra_len = 10 ** 6


def _hann(m):
    window = m.transform.spectrogram.window
    window.copy_(torch.hann_window(len(window)))


@pytest.mark.parametrize("cls,change", [
    (NAttn1DDecayRpbv1, _flip_rpb), (NAttn2DDecayRpbv1, _flip_rpb),
    (NAttn1DDecayRpbv1, _drop_rpe), (NAttn2DDecayRpbv1, _drop_rpe),
    (NAttn1DDecayRpbv1, _drop_mask), (NAttn2DDecayRpbv1, _drop_mask),
    (GAttn1DStaticv1, _drop_ntk), (AxialAttnStaticv1, _drop_ntk),
    (MelSpectrogramTorchFix, _hann)])
def test_these_weights_show_errors(model, cls, change):
    """The comparison above is worth something: a change in one kind of module moves the
    embedding by far more than the difference allowed there."""
    wav, other = _wav(1, 20000), copy.deepcopy(model)
    for m in other.modules():
        if isinstance(m, cls):
            change(m)
    assert _difference(_embed(other, wav), _embed(model, wav)) > 1e-2


@pytest.mark.parametrize("samples", [1, 100, 256, 257, 479])
def test_too_short_audio(session, samples):
    """The graph has no length test: ONNX Runtime fails or gives NaN (which of the two up to
    256 samples depends on its version), never numbers."""
    try:
        got = session.run(None, {"speech": _wav(1, samples).numpy()})[0]
    except Exception as e:
        assert "ONNXRuntimeError" in str(e)
    else:
        assert got.shape == (1, 192) and np.isnan(got).all()


# --------------------------------------------------------------------------- #
# graph
# --------------------------------------------------------------------------- #
def test_interface(exported):
    m = onnx.load(str(exported))
    onnx.checker.check_model(m, full_check=True)
    assert [(o.domain, o.version) for o in m.opset_import] == [("", 17)]
    assert {n.domain for n in m.graph.node} == {""}

    def ports(values):
        return [(v.name, v.type.tensor_type.elem_type,
                 [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim])
                for v in values]

    assert ports(m.graph.input) == [("speech", onnx.TensorProto.FLOAT, ["batch", "samples"])]
    assert ports(m.graph.output) == [("embedding", onnx.TensorProto.FLOAT, ["batch", 192])]


def test_head_is_left_out(files, exported, tmp_path):
    state = torch.load(files / "model.pth", weights_only=True)
    assert "loss.weight" in state
    torch.save({k: v for k, v in state.items() if not k.startswith("loss.")},
               tmp_path / "no_head.pth")
    eo.main(["--ckpt", str(tmp_path / "no_head.pth"), "--config", str(files / "config.yaml"),
             "--output", str(tmp_path / "m.onnx")])
    assert (tmp_path / "m.onnx").read_bytes() == exported.read_bytes()


def test_default_config(tmp_path, capsys, hard_links):
    """The command of the documentation: no --config, the released LMFT model."""
    torch.manual_seed(0)
    torch.save(C2DST.from_config(None).state_dict(), tmp_path / "w.pth")
    eo.main(["--ckpt", str(tmp_path / "w.pth"), "--output", str(tmp_path / "m.onnx")])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("2 x 24000 samples (75 attention frames)")
    assert lines[1].startswith("1 x 144000 samples (450 attention frames)")
    assert (tmp_path / "m.onnx").stat().st_size > 2 ** 20


def test_model_is_left_as_it_is(model):
    wav, before = _wav(1, 5000), [(n, type(m)) for n, m in model.named_modules()]
    want = _embed(model, wav)
    copied = eo.exportable(model)
    assert not any(type(m) in eo.REPLACEMENTS for m in copied.modules())
    assert [(n, type(m)) for n, m in model.named_modules()] == before
    assert (_embed(model, wav) == want).all()
    assert _difference(_embed(copied, wav), want) < 2e-5


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["file", "directory", "broken link"])
def test_existing_output_is_refused(files, tmp_path, monkeypatch, kind):
    out = tmp_path / "m.onnx"
    if kind == "file":
        out.write_text("old")
    elif kind == "directory":
        out.mkdir()
    else:
        with _skip_without("symbolic links"):
            out.symlink_to(tmp_path / "missing")

    def load(*a, **k):
        raise AssertionError("the weights were read")

    monkeypatch.setattr(eo, "load_model", load)
    before = os.lstat(out)
    with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
        eo.main(_args(files, out))
    assert os.lstat(out) == before and os.listdir(tmp_path) == ["m.onnx"]


@pytest.mark.parametrize("output", ["", ".", "new/", "new/.", "new/.."])
def test_output_without_a_file_name_is_refused(files, tmp_path, monkeypatch, output):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eo, "load_model", None)  # not called
    with pytest.raises(SystemExit, match="does not end in a file name"):
        eo.main(_args(files, output))
    assert os.listdir(tmp_path) == []


def _write_part(model, path):
    with open(path, "wb") as f:
        f.write(b"part")


@pytest.fixture
def quick(monkeypatch):
    """No real export: the file handling only."""
    monkeypatch.setattr(eo, "load_model", lambda ckpt, config: None)
    monkeypatch.setattr(eo, "write_onnx", _write_part)
    monkeypatch.setattr(eo, "compare", lambda model, path: None)


def test_output_through_a_linked_directory(files, tmp_path, monkeypatch, quick, hard_links):
    """link/.. is the parent of the link's target, not the directory of the link.  The
    temporary file is there too: a hard link to another file system fails."""
    seen = []
    monkeypatch.setattr(eo, "compare", lambda model, path: seen.append(os.path.dirname(path)))
    (tmp_path / "a" / "target").mkdir(parents=True)
    (tmp_path / "b").mkdir()
    with _skip_without("symbolic links"):
        (tmp_path / "b" / "link").symlink_to(tmp_path / "a" / "target")
    eo.main(_args(files, f"{tmp_path}/b/link/../m.onnx"))
    assert sorted(os.listdir(tmp_path / "a")) == ["m.onnx", "target"]
    assert os.listdir(tmp_path / "b") == ["link"]
    assert len(seen) == 1 and os.path.samefile(seen[0], tmp_path / "a")


@pytest.mark.parametrize("taken", [False, True])
def test_output_through_its_own_name(request, files, tmp_path, capsys, quick, taken):
    """m.onnx/../m.onnx is m.onnx, not a file next to a new directory m.onnx.  The path as
    given cannot be opened then: the message names one that can."""
    out = tmp_path / "m.onnx"
    if taken:
        out.write_text("old")
        with pytest.raises(SystemExit, match="m.onnx/../m.onnx already exists"):
            eo.main(_args(files, f"{out}/../m.onnx"))
    else:
        request.getfixturevalue("hard_links")
        eo.main(_args(files, f"{out}/../m.onnx"))
        with open(capsys.readouterr().out.split(": ")[0]) as f:
            assert f.read() == "part"
    assert out.read_text() == ("old" if taken else "part") and os.listdir(tmp_path) == ["m.onnx"]


def test_output_moved_right_after_the_link(files, tmp_path, monkeypatch, capsys, quick, hard_links):
    """The export is finished: no error."""
    real = os.link

    def link(src, dst):
        real(src, dst)
        os.rename(dst, tmp_path / "moved")

    monkeypatch.setattr(os, "link", link)
    eo.main(_args(files, tmp_path / "m.onnx"))
    assert "m.onnx: 0.0 MiB" in capsys.readouterr().out and os.listdir(tmp_path) == ["moved"]


@pytest.mark.parametrize("encoding,shown", [
    ("ascii", "\\ud55c\\uae00"), ("utf-8", "\ud55c\uae00")])
def test_path_that_stdout_cannot_encode(files, tmp_path, monkeypatch, quick, hard_links, encoding,
                                        shown):
    stdout = io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)
    out = tmp_path / "\ud55c\uae00" / "m.onnx"  # a Korean name
    eo.main(_args(files, out))
    stdout.flush()
    assert f"{shown}{os.sep}m.onnx: 0.0 MiB" in stdout.buffer.getvalue().decode(encoding)
    assert out.read_bytes() == b"part"


def test_output_in_the_current_directory_with_a_long_name(files, tmp_path, monkeypatch, quick,
                                                          hard_links):
    monkeypatch.chdir(tmp_path)
    name = "m" * 250 + ".onnx"  # 255 bytes, the most a file name can have
    eo.main(_args(files, name))
    assert os.listdir(tmp_path) == [name]


def test_output_made_during_the_export_is_refused(files, tmp_path, monkeypatch, quick,
                                                  hard_links):
    out = tmp_path / "m.onnx"
    monkeypatch.setattr(eo, "compare", lambda model, path: out.write_text("other"))
    with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
        eo.main(_args(files, out))
    assert out.read_text() == "other" and os.listdir(tmp_path) == ["m.onnx"]


@pytest.mark.parametrize("taken", ["file", "broken link"])
def test_output_made_at_the_last_moment_is_kept(files, tmp_path, monkeypatch, quick, hard_links,
                                                taken):
    out, real = tmp_path / "m.onnx", os.link

    def link(src, dst):
        if taken == "file":
            out.write_text("other")
        else:
            with _skip_without("symbolic links"):
                out.symlink_to(tmp_path / "missing")
        real(src, dst)

    monkeypatch.setattr(os, "link", link)
    with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
        eo.main(_args(files, out))
    assert os.listdir(tmp_path) == ["m.onnx"]
    assert out.is_symlink() if taken == "broken link" else out.read_text() == "other"


@pytest.mark.parametrize("linked", [False, True])
def test_interrupt_at_the_link(request, files, tmp_path, monkeypatch, quick, linked):
    """Ctrl-C before the file gets its name leaves nothing, after it the finished file.  There
    is no output before the link, not even an empty one."""
    if linked:
        request.getfixturevalue("hard_links")
    real = os.link

    def link(src, dst):
        assert not os.path.lexists(dst)
        if linked:
            real(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", link)
    with pytest.raises(KeyboardInterrupt):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == (["m.onnx"] if linked else [])
    if linked:
        assert (tmp_path / "m.onnx").read_bytes() == b"part"


@pytest.mark.parametrize("taken", [False, True])
def test_folder_without_hard_links_is_refused(files, tmp_path, monkeypatch, quick, taken):
    out = tmp_path / "m.onnx"

    def link(src, dst):
        if taken:
            out.write_text("other")
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", link)
    with pytest.raises(SystemExit, match="m.onnx could not be written as a hard link: .*Operation "
                                         "not permitted.*write to another folder"):
        eo.main(_args(files, out))
    assert os.listdir(tmp_path) == (["m.onnx"] if taken else [])
    if taken:
        assert out.read_text() == "other"


@pytest.mark.parametrize("fails", [False, True])
def test_temporary_file_that_cannot_be_removed(request, files, tmp_path, monkeypatch, capsys,
                                               quick, fails):
    """The outcome of the export stays as it is; the file is named on stderr."""
    if not fails:
        request.getfixturevalue("hard_links")

    def unlink(path):
        raise PermissionError(errno.EACCES, "Permission denied")

    def write(model, path):
        raise RuntimeError("stop")

    monkeypatch.setattr(os, "unlink", unlink)
    if fails:
        monkeypatch.setattr(eo, "write_onnx", write)
        with pytest.raises(RuntimeError, match="stop"):
            eo.main(_args(files, tmp_path / "m.onnx"))
    else:
        eo.main(_args(files, tmp_path / "m.onnx"))
        assert (tmp_path / "m.onnx").read_bytes() == b"part"
    tmp, = tmp_path.glob(".export_onnx.*")
    assert f"{tmp} could not be removed" in capsys.readouterr().err


@pytest.mark.parametrize("umask", [0o022, 0o077])
def test_mode_follows_umask(files, tmp_path, quick, hard_links, umask):
    old = os.umask(umask)
    try:
        eo.main(_args(files, tmp_path / "m.onnx"))
    finally:
        os.umask(old)
    assert os.stat(tmp_path / "m.onnx").st_mode & 0o777 == 0o666 & ~umask


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_failed_export_leaves_nothing(files, tmp_path, monkeypatch, error):
    def write(model, path):
        _write_part(model, path)
        raise error("stop")

    monkeypatch.setattr(eo, "write_onnx", write)
    with pytest.raises(error, match="stop"):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []


def test_interrupted_close_leaves_nothing(files, tmp_path, monkeypatch, quick):
    real = os.close

    def close(fd):
        real(fd)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "close", close)
    with pytest.raises(KeyboardInterrupt):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []


def test_checker_error_leaves_nothing(files, tmp_path, monkeypatch):
    """A graph without a name: onnx.checker refuses it."""
    def write(model, path):
        ports = [onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, ["b", None])
                 for n in ("speech", "embedding")]
        node = onnx.helper.make_node("Identity", ["speech"], ["embedding"])
        onnx.save(onnx.helper.make_model(onnx.helper.make_graph(
            [node], "", ports[:1], ports[1:])), path)

    monkeypatch.setattr(eo, "write_onnx", write)
    with pytest.raises(onnx.checker.ValidationError, match="name"):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []


def test_graph_wrong_below_extra_len_leaves_nothing(files, tmp_path, monkeypatch, capsys):
    """NTK scaling below extra_len too: only the short comparison input shows it."""
    real = eo.rope

    def rope(q, k, length, rates, ref_length=None, base=None):
        if ref_length is not None:
            ratio = (torch.arange(length).float()[-1] + 1) / ref_length
            exponent = 1 + (1 + 2 / (q.shape[-1] - 2)) * torch.log(ratio) / np.log(base)
            rates = torch.where(rates >= 1, rates, rates ** exponent)
        return real(q, k, length, rates)

    monkeypatch.setattr(eo, "rope", rope)
    with pytest.raises(SystemExit, match="ONNX Runtime and PyTorch differ"):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert capsys.readouterr().out.startswith("2 x 3200 samples (10 attention")
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("shortest,longest,text", [
    (12960, 12960, "gives 41 attention frames, not fewer than extra_len = 40"),
    (12640, 12960, "gives 40 attention frames, not fewer than extra_len = 40"),
    (0, 12640, "gives 40 attention frames, not more than extra_len = 40")])
def test_comparison_needs_both_sides_of_extra_len(model, exported, monkeypatch, shortest,
                                                  longest, text):
    monkeypatch.setattr(eo, "noise",
                        lambda batch, n: _wav(batch, min(max(n, shortest), longest)))
    with pytest.raises(SystemExit, match=text):
        eo.compare(model, str(exported))


def _config(files, frontend_conf={}, **encoder_conf):
    cfg = yaml.safe_load((files / "config.yaml").read_text())
    cfg["frontend_conf"].update(frontend_conf)
    cfg["encoder_conf"].update(encoder_conf)
    return cfg


def _other_config(files, tmp_path, **conf):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(_config(files, **conf)))
    return ["--ckpt", str(files / "model.pth"), "--config", str(tmp_path / "config.yaml"),
            "--output", str(tmp_path / "m.onnx")]


@pytest.mark.parametrize("extra_len", [1, 2])
def test_config_with_no_input_below_extra_len_is_refused(files, tmp_path, extra_len):
    """The pooling needs 2 frames."""
    with pytest.raises(SystemExit, match="480 samples gives 2 attention frames, not fewer than "
                                         f"extra_len = {extra_len};"):
        eo.main(_other_config(files, tmp_path, extra_len=extra_len))
    assert os.listdir(tmp_path) == ["config.yaml"]


def test_config_with_a_long_stem_stride(files, tmp_path, capsys, hard_links):
    eo.main(_other_config(files, tmp_path, extra_len=4, stem_stride=[1, 4]))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("2 x 800 samples (2 attention")
    assert lines[1].startswith("1 x 3840 samples (6 attention")
    assert sorted(os.listdir(tmp_path)) == ["config.yaml", "m.onnx"]


def _frames(model, samples):
    with torch.no_grad():
        feats, _ = model.frontend(_wav(1, samples))
        return model.encoder.stem(feats.unsqueeze(1).transpose(2, 3)).shape[1]


@pytest.mark.parametrize("conf,samples,frames", [
    (dict(extra_len=300), (96000, 24000, 144000), (300, 75, 450)),  # released LMFT
    (dict(extra_len=150), (48000, 12000, 72000), (150, 38, 225)),  # pretraining
    (dict(stem_stride=[1, 1]), (6400, 1600, 9600), (40, 10, 60)),
    (dict(stem_stride=1), (6400, 1600, 9600), (40, 10, 60)),
    (dict(extra_len=4, stem_stride=[1, 3]), (1920, 640, 2880), (4, 2, 6)),
    (dict(extra_len=4, stem_stride=[1, 4]), (2560, 800, 3840), (4, 2, 6)),
    (dict(extra_len=7, stem_padding=[1, 4]), (2240, 560, 3360), (11, 6, 15)),
    (dict(extra_len=10, stem_padding=[1, 7]), (3200, 480, 4800), (17, 9, 22)),
    (dict(extra_len=3, frontend_conf=dict(hop_length=320)), (1920, 960, 2880), (3, 2, 5)),
    (dict(extra_len=4, frontend_conf=dict(n_fft=1024)), (1280, 513, 1920), (4, 2, 6)),
    (dict(extra_len=4, frontend_conf=dict(n_fft=1024), stem_stride=1), (640, 513, 960), (4, 3, 6)),
    (dict(extra_len=3, stem_stride=1, stem_kernel_size=[3, 4]), (640, 640, 960), (2, 2, 4)),
    (dict(extra_len=300, stem_kernel_size=[3, 103]), (96000, 24000, 144000), (250, 25, 400)),
    (dict(extra_len=10, stem_stride=1, stem_kernel_size=[3, 5], stem_padding="same"),
     (1600, 480, 2400), (11, 4, 16))])
def test_input_samples(files, conf, samples, frames):
    """The short input lies below extra_len, the long one above, and the model accepts all."""
    model = C2DST.from_config(_config(files, **conf)).eval()
    assert eo.input_samples(model) == samples
    assert tuple(_frames(model, n) for n in samples) == frames
    assert np.isfinite(_embed(model, _wav(1, samples[1]))).all()
    extra_len = model.encoder.extra_len
    least = eo.least_samples(model, extra_len + 1)
    assert (_frames(model, least), _frames(model, least - 1)) == (extra_len + 1, extra_len)


def test_config_without_a_hop_ends_with_an_error(files, tmp_path):
    with pytest.raises(RuntimeError, match="stride"):
        eo.main(_other_config(files, tmp_path, frontend_conf=dict(hop_length=0)))
    assert os.listdir(tmp_path) == ["config.yaml"]


def test_embedding_of_zeros_is_refused(model, exported):
    zeros = copy.deepcopy(model)
    for p in zeros.projector.fc.parameters():
        p.data.zero_()
    with pytest.raises(SystemExit, match="all zeros, so there is nothing to compare"):
        eo.compare(zeros, str(exported))


def test_differing_graph_leaves_nothing(files, tmp_path, monkeypatch):
    """A graph without the NTK scaling is right up to extra_len only."""
    class NoScaling(eo.GlobalAttention):
        def __init__(self, src):
            super().__init__(src)
            self.extra_len = None

    monkeypatch.setitem(eo.REPLACEMENTS, GAttn1DStaticv1, NoScaling)
    with pytest.raises(SystemExit, match="ONNX Runtime and PyTorch differ"):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []


def test_config_argument(files, tmp_path, monkeypatch, quick, hard_links):
    """Left out: None, the released LMFT model.  Given: the mapping in the file."""
    seen = []
    monkeypatch.setattr(eo, "load_model", lambda ckpt, config: seen.append((ckpt, config)))
    eo.main(["--ckpt", "w.pth", "--output", str(tmp_path / "1.onnx")])
    eo.main(_args(files, tmp_path / "2.onnx"))
    config = yaml.safe_load((files / "config.yaml").read_text())
    assert config["encoder_conf"]["extra_len"] == EXTRA_LEN
    assert seen == [("w.pth", None), (str(files / "model.pth"), config)]


@pytest.mark.parametrize("text", ["", "# comment\n", "null\n", "{}\n", "- encoder\n", "encoder\n"])
def test_config_without_model_keys_is_refused(tmp_path, monkeypatch, text):
    (tmp_path / "config.yaml").write_text(text)
    monkeypatch.setattr(eo, "load_model", None)  # not called
    with pytest.raises(SystemExit, match="not a mapping"):
        eo.main(["--ckpt", "w.pth", "--config", str(tmp_path / "config.yaml"),
                 "--output", str(tmp_path / "m.onnx")])
    assert os.listdir(tmp_path) == ["config.yaml"]


def test_config_that_is_not_utf8_is_refused(files, tmp_path, monkeypatch):
    text = "# \ud55c\uad6d\uc5b4\n" + (files / "config.yaml").read_text()  # a Korean comment
    (tmp_path / "config.yaml").write_bytes(text.encode("cp949"))
    monkeypatch.setattr(eo, "load_model", None)  # not called
    with pytest.raises(SystemExit, match="config.yaml is not UTF-8 text"):
        eo.main(["--ckpt", "w.pth", "--config", str(tmp_path / "config.yaml"),
                 "--output", str(tmp_path / "m.onnx")])
    assert os.listdir(tmp_path) == ["config.yaml"]


@pytest.mark.parametrize("name", ["onnx", "onnxruntime"])
def test_missing_package(files, tmp_path, monkeypatch, name):
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(SystemExit, match="pip install onnx onnxruntime"):
        eo.main(_args(files, tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []
