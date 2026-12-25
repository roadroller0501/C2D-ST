"""tools/ark_to_npz.py on a small ark written with kaldiio."""
import importlib.util
import os
import sys

import numpy as np
import pytest

kaldiio = pytest.importorskip("kaldiio")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("ark_to_npz",
                                               os.path.join(ROOT, "tools/ark_to_npz.py"))
ark_to_npz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ark_to_npz)

EMB = {f"id1/v/{i}.wav": np.random.default_rng(i).standard_normal(192) for i in range(3)}


@pytest.fixture
def ark(tmp_path):
    path = tmp_path / "xvector.ark"
    kaldiio.save_ark(str(path), {k: v.astype(np.float32) for k, v in EMB.items()})
    return path


def _list(tmp_path, ids):
    path = tmp_path / "wav.scp"
    path.write_text("".join(f"{u} /data/{u}\n" for u in ids) + "\n")
    return str(path)


@pytest.mark.parametrize("with_list", [False, True])
def test_values_and_keys(ark, tmp_path, with_list):
    out = tmp_path / "emb.npz"
    args = ["--list", _list(tmp_path, reversed(EMB))] if with_list else []
    ark_to_npz.main([str(ark), str(out), *args])
    got = np.load(out)
    assert list(got) == list(EMB)
    for k, v in EMB.items():
        assert got[k].dtype == np.float32
        np.testing.assert_array_equal(got[k], v.astype(np.float32))


def test_float64_ark_gives_float32(tmp_path):
    kaldiio.save_ark(str(tmp_path / "d.ark"), {"u": EMB["id1/v/0.wav"]})
    ark_to_npz.main([str(tmp_path / "d.ark"), str(tmp_path / "emb.npz")])
    assert np.load(tmp_path / "emb.npz")["u"].dtype == np.float32


@pytest.mark.parametrize("name", ["emb", "emb.npz", "emb.v1"])
def test_message_names_the_file_written(ark, tmp_path, capsys, name):
    out = tmp_path / "out"
    out.mkdir()
    ark_to_npz.main([str(ark), str(out / name)])
    written, = out.iterdir()
    assert capsys.readouterr().out == f"wrote {written}: {len(EMB)} embeddings\n"


def test_duplicate_id_stops(ark, tmp_path):
    first = next(iter(EMB))
    kaldiio.save_ark(str(ark), {first: np.zeros(192, np.float32)}, append=True)
    with pytest.raises(SystemExit, match=f"utterance {first} appears twice"):
        ark_to_npz.main([str(ark), str(tmp_path / "emb.npz")])
    assert not (tmp_path / "emb.npz").exists()


@pytest.mark.parametrize("ids,msg", [
    ([*EMB, "id1/v/9.wav"], r"1 ids of .* missing \(e.g. \['id1/v/9.wav'\]\), 0 not in the list"),
    (list(EMB)[1:], r"0 ids of .* missing .*, 1 not in the list \(e.g. \['id1/v/0.wav'\]\)")],
    ids=["missing", "extra"])
def test_ids_must_equal_the_list(ark, tmp_path, ids, msg):
    with pytest.raises(SystemExit, match=msg):
        ark_to_npz.main([str(ark), str(tmp_path / "emb.npz"), "--list", _list(tmp_path, ids)])
    assert not (tmp_path / "emb.npz").exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
