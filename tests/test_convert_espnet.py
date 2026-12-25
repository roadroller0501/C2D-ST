"""c2dst.wespeaker.convert_espnet on a synthetic ESPnet state dict: strict load
without --num_class (head dropped) and with it (first N rows kept).  CPU; needs WeSpeaker."""
import os
import sys

import pytest
import torch

pytest.importorskip("wespeaker")

from c2dst.model import C2DST  # noqa: E402
from c2dst.wespeaker import convert_espnet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFER = os.path.join(ROOT, "recipes/wespeaker/conf/c2dst_infer.yaml")
LMFT = os.path.join(ROOT, "recipes/wespeaker/conf/c2dst_lmft.yaml")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    torch.manual_seed(0)
    sd = C2DST.from_config(None, with_loss=True).state_dict()  # 17982-row jt head
    path = tmp_path_factory.mktemp("ckpt") / "espnet.pth"
    torch.save(sd, path)
    return path, sd


def test_without_num_class_drops_head(ckpt, tmp_path):
    path, sd = ckpt
    out = tmp_path / "a.pt"
    convert_espnet.main(["--checkpoint", str(path), "--config", INFER, "--output", str(out)])
    got = torch.load(out)
    assert not any(k.startswith(("projection.", "loss.")) for k in got)
    assert len(got) == len(sd) - 2


@pytest.mark.parametrize("n,conf", [(5994, INFER), (5994, LMFT), (17982, INFER), (1, INFER)])
def test_with_num_class(ckpt, tmp_path, n, conf):
    path, sd = ckpt
    out = tmp_path / "b.pt"
    convert_espnet.main(["--checkpoint", str(path), "--config", conf, "--output", str(out),
                         "--num_class", str(n)])
    got = torch.load(out)
    assert torch.equal(got["projection.weight"], sd["loss.weight"][:n])
    assert torch.equal(got["projection.bias"], sd["loss.bias"])


@pytest.mark.parametrize("n", [0, -1, 17983])
def test_num_class_out_of_range(ckpt, tmp_path, n):
    path, _ = ckpt
    with pytest.raises(ValueError):
        convert_espnet.main(["--checkpoint", str(path), "--config", INFER,
                             "--output", str(tmp_path / "c.pt"), "--num_class", str(n)])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
