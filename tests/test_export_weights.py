"""tools/export_weights.py on a synthetic LMFT checkpoint (CPU): config checks,
config location, no overwrite, atomic publish."""
import copy
import importlib.util
import os
import sys

import pytest
import torch
import yaml

from c2dst.model import LMFT_CONFIG, C2DST

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("export_weights",
                                               os.path.join(ROOT, "tools/export_weights.py"))
ew = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ew)


@pytest.fixture(scope="module")
def state():
    torch.manual_seed(0)
    return C2DST.from_config(None, with_loss=True).state_dict()


def _exp(tmp_path, state, **cfg_over):
    d = tmp_path / "exp"
    d.mkdir(exist_ok=True)
    cfg = dict(copy.deepcopy(LMFT_CONFIG), version="202612.post1", **cfg_over)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    torch.save(state, d / "2epoch.pth")
    return d


def test_export_ok(tmp_path, state):
    d = _exp(tmp_path, state)
    out = tmp_path / "w"
    ew.main(["--checkpoint", str(d / "2epoch.pth"), "--out_dir", str(out)])
    assert sorted(os.listdir(out)) == ["c2dst_lmft.pth", "c2dst_lmft_with_loss.pth"]
    assert [n for n in os.listdir(tmp_path) if n.startswith(".")] == []


def _main(d, out):
    ew.main(["--checkpoint", str(d / "2epoch.pth"), "--out_dir", str(out)])


@pytest.mark.parametrize("umask,parent_mode", [(0o022, 0o755), (0o077, 0o755), (0o022, 0o2755)])
def test_out_dir_mode_follows_umask(tmp_path, state, monkeypatch, umask, parent_mode):
    """As a directory made by mkdir, setgid of the parent included; 0700 until it is complete."""
    d, parent, seen = _exp(tmp_path, state), tmp_path / "p", []
    parent.mkdir()
    parent.chmod(parent_mode)
    real = torch.save

    def save(obj, path, *a, **k):
        seen.append(os.stat(os.path.dirname(path)).st_mode & 0o777)
        return real(obj, path, *a, **k)

    monkeypatch.setattr(ew.torch, "save", save)
    old = os.umask(umask)
    try:
        _main(d, parent / "w")
    finally:
        os.umask(old)
    assert os.stat(parent / "w").st_mode & 0o7777 == 0o777 & ~umask | parent_mode & 0o2000
    assert seen == [0o700, 0o700]


def test_failing_chmod_leaves_nothing(tmp_path, state, monkeypatch):
    d = _exp(tmp_path, state)

    def chmod(*a, **k):
        raise PermissionError("chmod")

    monkeypatch.setattr(os, "chmod", chmod)
    with pytest.raises(PermissionError):
        _main(d, tmp_path / "w")
    assert os.listdir(tmp_path) == ["exp"]


def _snapshot(path):
    st = os.lstat(path)
    files = {f: (path / f).read_text() for f in os.listdir(path)} if path.is_dir() else None
    return st.st_ino, st.st_mode, st.st_gid, files


@pytest.mark.parametrize("held", [None, "README", "c2dst_lmft_with_loss.pth"])
@pytest.mark.parametrize("mode", [0o700, 0o2770])
def test_existing_out_dir_is_refused(tmp_path, state, monkeypatch, held, mode):
    d, out = _exp(tmp_path, state), tmp_path / "w"
    out.mkdir()
    if held:
        (out / held).write_text("old")
    if os.getgroups():  # another group than a new directory gets, where the user has one
        os.chown(out, -1, os.getgroups()[-1])
    out.chmod(mode)
    before = _snapshot(out)

    def load(*a, **k):
        raise AssertionError("the checkpoint was read")

    monkeypatch.setattr(ew.torch, "load", load)
    for arg in (str(out), f"{out}/"):
        with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
            _main(d, arg)
    assert _snapshot(out) == before
    assert sorted(os.listdir(tmp_path)) == ["exp", "w"]


@pytest.mark.parametrize("broken", [False, True])
def test_linked_out_dir_is_refused(tmp_path, state, broken):
    d, real, link = _exp(tmp_path, state), tmp_path / "real", tmp_path / "w"
    if not broken:
        real.mkdir(0o700)
    link.symlink_to(real)
    before = [_snapshot(p) for p in (link, real) if os.path.lexists(p)]
    for arg in (str(link), f"{link}/"):
        with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
            _main(d, arg)
    assert [_snapshot(p) for p in (link, real) if os.path.lexists(p)] == before
    assert sorted(os.listdir(tmp_path)) == (["exp", "w"] if broken else ["exp", "real", "w"])


def test_out_dir_made_during_the_export_is_refused(tmp_path, state, monkeypatch):
    d, out, before = _exp(tmp_path, state), tmp_path / "w", []
    real = torch.save

    def save(obj, path, *a, **k):
        if not before:
            out.mkdir(0o750)
            before.append(_snapshot(out))
        return real(obj, path, *a, **k)

    monkeypatch.setattr(ew.torch, "save", save)
    with pytest.raises(SystemExit, match="already exists; nothing is overwritten"):
        _main(d, out)
    assert [_snapshot(out)] == before
    assert sorted(os.listdir(tmp_path)) == ["exp", "w"]


@pytest.mark.parametrize("version,pooling,ok", [
    ("202402", "chn_attn_stat", True), ("202612.post1", "chn_attn_stat", False),
    ("202409", "chn_attn_stat", False), ("202612.post1", "chn_attn_stat_legacy", True)])
def test_pooling_by_version(version, pooling, ok):
    cfg = dict(copy.deepcopy(LMFT_CONFIG), version=version, pooling=pooling)
    assert (ew.config_mismatch(cfg) == []) == ok


def test_pretrain_config_refused(tmp_path, state):
    d = _exp(tmp_path, state, spk_num=17982)
    with pytest.raises(SystemExit):
        ew.main(["--checkpoint", str(d / "2epoch.pth"), "--out_dir", str(tmp_path / "w")])
    assert not (tmp_path / "w").exists()


@pytest.mark.parametrize("wrap,top", [
    (lambda s: {"model": s, "optimizers": [{}], "epoch": 2}, r"\['model', 'optimizers', 'epoch'\]"),
    (lambda s: list(s.values()), "list")], ids=["checkpoint", "list"])
def test_file_that_is_not_a_state_dict_is_refused(tmp_path, state, wrap, top):
    d = _exp(tmp_path, state)
    torch.save(wrap(state), d / "checkpoint.pth")
    with pytest.raises(SystemExit, match=rf"checkpoint\.pth is not a state_dict of tensors \(top "
                                         rf"level: {top}\).*Give an epoch file.*2epoch\.pth"):
        ew.main(["--checkpoint", str(d / "checkpoint.pth"), "--out_dir", str(tmp_path / "w")])
    assert os.listdir(tmp_path) == ["exp"]


def test_config_elsewhere(tmp_path, state):
    d = _exp(tmp_path, state)
    other = tmp_path / "other.yaml"
    other.write_text((d / "config.yaml").read_text())
    args = ["--checkpoint", str(d / "2epoch.pth"), "--config", str(other)]
    with pytest.raises(SystemExit):
        ew.main(args + ["--out_dir", str(tmp_path / "w1")])
    ew.main(args + ["--out_dir", str(tmp_path / "w2"), "--allow_config_elsewhere"])
    assert (tmp_path / "w2" / "c2dst_lmft.pth").exists()


def test_default_config_linked_from_elsewhere(tmp_path, state):
    """config.yaml in the checkpoint's directory that is a link to another run's file."""
    d = _exp(tmp_path, state)
    other = tmp_path / "other_run"
    other.mkdir()
    os.rename(d / "config.yaml", other / "config.yaml")
    os.symlink(other / "config.yaml", d / "config.yaml")
    args = ["--checkpoint", str(d / "2epoch.pth")]
    with pytest.raises(SystemExit, match="is not in the checkpoint's directory"):
        ew.main(args + ["--out_dir", str(tmp_path / "w1")])
    assert not (tmp_path / "w1").exists()
    ew.main(args + ["--out_dir", str(tmp_path / "w2"), "--allow_config_elsewhere"])
    assert (tmp_path / "w2" / "c2dst_lmft.pth").exists()


@pytest.mark.parametrize("name", ["", ".", "..", "../exp/2epoch", "sub/x", "ABS"])
def test_name_must_be_a_file_name(tmp_path, state, name):
    d = _exp(tmp_path, state)
    ckpt = d / "2epoch.pth"
    before = ckpt.read_bytes()
    if name == "ABS":
        name = str(d / "2epoch")  # would replace the checkpoint itself
    with pytest.raises(SystemExit):
        ew.main(["--checkpoint", str(ckpt), "--out_dir", str(tmp_path / "w"), "--name", name])
    assert ckpt.read_bytes() == before
    assert sorted(os.listdir(d)) == ["2epoch.pth", "config.yaml"]
    assert not (tmp_path / "w").exists()


def test_extra_null_key_is_a_difference():
    assert ew.config_mismatch(copy.deepcopy(LMFT_CONFIG)) == []
    cfg = copy.deepcopy(LMFT_CONFIG)
    cfg["encoder_conf"]["new_option"] = None
    assert ew.config_mismatch(cfg) == ["encoder_conf.new_option: None (released: not set)"]
    cfg = copy.deepcopy(LMFT_CONFIG)
    del cfg["loss_conf"]["jt"]
    assert ew.config_mismatch(cfg) == ["loss_conf.jt: not set (released: True)"]
    cfg = copy.deepcopy(LMFT_CONFIG)
    cfg["pooling_conf"] = None  # an empty section is not a difference
    assert ew.config_mismatch(cfg) == []


def test_failure_leaves_nothing(tmp_path, state, monkeypatch):
    d = _exp(tmp_path, state)
    calls = []
    real = torch.save

    def failing_save(obj, path, *a, **k):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(obj, path, *a, **k)

    monkeypatch.setattr(ew.torch, "save", failing_save)
    with pytest.raises(OSError):
        ew.main(["--checkpoint", str(d / "2epoch.pth"), "--out_dir", str(tmp_path / "w")])
    assert not (tmp_path / "w").exists()
    assert [n for n in os.listdir(tmp_path) if n.startswith(".")] == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
