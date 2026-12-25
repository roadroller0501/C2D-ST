"""ESPnet's cosineannealingwarmuprestartsfix (stepped as ESPnet's trainer steps it)
against the WeSpeaker scheduler: the LR of every optimizer update is equal.

CPU only; needs ESPnet (skipped without it).
"""
import sys

import pytest
import torch

pytest.importorskip("espnet2")

from c2dst.espnet.scheduler import CosineAnnealingWarmupRestartsFix as EspScheduler  # noqa: E402
from c2dst.wespeaker.scheduler import CosineAnnealingWarmupRestartsFix as WsScheduler  # noqa: E402
from c2dst.wespeaker.scheduler import cosine_warmup_lr  # noqa: E402


def _opt(lr):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def _espnet_lrs(n, **kw):
    opt = _opt(kw["max_lr"])
    sch = EspScheduler(opt, **kw)
    lrs = []
    for _ in range(n):
        lrs.append(opt.param_groups[0]["lr"])  # LR of this update
        opt.step()
        sch.step()  # ESPnet's trainer: once per optimizer update
    return lrs


CONFS = [
    # pretraining and LMFT schedules, shortened (same shape), plus warmup 0 and gamma
    dict(first_cycle_steps=1000, cycle_mult=2.0, max_lr=0.008, min_lr=8e-8, warmup_steps=100),
    dict(first_cycle_steps=569, cycle_mult=2.0, max_lr=3e-4, min_lr=3e-8, warmup_steps=57),
    dict(first_cycle_steps=700, cycle_mult=1.0, max_lr=0.01, min_lr=1e-5, warmup_steps=0),
    dict(first_cycle_steps=500, cycle_mult=1.5, max_lr=0.01, min_lr=1e-5, warmup_steps=50,
         gamma=0.5),
]


@pytest.mark.parametrize("conf", CONFS, ids=range(len(CONFS)))
def test_lr_equal(conf):
    n = 4000
    ref = _espnet_lrs(n, **conf)
    opt = _opt(conf["max_lr"])
    ws = WsScheduler(opt, **conf)
    got = []
    for k in range(n):
        got.append(opt.param_groups[0]["lr"])
        ws.step(k + 1)  # c2dst.wespeaker.executor: step(n) after the n-th update
    assert max(abs(a - b) for a, b in zip(got, ref)) == 0.0
    assert ref[0] == conf["min_lr"]


def test_invalid_args():
    with pytest.raises(ValueError):
        WsScheduler(_opt(1.0), first_cycle_steps=10, max_lr=1.0, min_lr=0.0,
                    warmup_steps=1, cycle_mult=0.5)
    with pytest.raises(ValueError):
        WsScheduler(_opt(1.0), first_cycle_steps=10, max_lr=1.0, min_lr=0.0,
                    warmup_steps=10)
    with pytest.raises(ValueError):
        cosine_warmup_lr(100, 10, 1.0, 0.0, 1, cycle_mult=0.9)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
