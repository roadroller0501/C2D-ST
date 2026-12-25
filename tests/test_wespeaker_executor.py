"""c2dst.wespeaker.executor update loop on CPU (float32): accumulation windows
after a resume, a new run in the same process, a non-finite grad norm, the AMP dtype of
several ranks, bad epoch lengths and intervals.

Needs WeSpeaker's training dependencies (tableprint, torchnet); skipped without them.
"""
import json
import logging
import sys

import pytest
import torch
import torch.nn as nn

pytest.importorskip("tableprint")
pytest.importorskip("torchnet")

from c2dst.wespeaker import executor  # noqa: E402
from c2dst.wespeaker.scheduler import CosineAnnealingWarmupRestartsFix  # noqa: E402

LOG = logging.getLogger("test")


class _Proj(nn.Module):  # WeSpeaker projection(embeds, targets) -> logits
    def forward(self, x, targets):
        return x


class _Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)
        self.projection = _Proj()

    def forward(self, x):
        return self.lin(x)


class _Wrap(nn.Module):  # stands in for DDP (.module)
    def __init__(self):
        super().__init__()
        self.module = _Core()

    def forward(self, x):
        return self.module(x)


class _Margin:
    def __init__(self, steps=None):
        self.steps = steps

    def step(self, it):
        if self.steps is not None:
            self.steps.append(it)

    def get_margin(self):
        return 0.0


class _Spy(torch.optim.SGD):
    """Records how many mini-batches contributed to each step."""

    def __init__(self, params, counter):
        super().__init__(params, lr=0.1)
        self.counter = counter
        self.windows = []

    def step(self, closure=None):
        self.windows.append(self.counter["since_zero"])
        return super().step(closure)

    def zero_grad(self, set_to_none=True):
        self.counter["since_zero"] = 0
        return super().zero_grad(set_to_none=set_to_none)


def _loader(n):
    g = torch.Generator().manual_seed(0)
    return [{"feat": torch.randn(2, 4, generator=g), "label": torch.tensor([0, 2])}
            for _ in range(n)]


def _run(model, opt, sched, epoch, epoch_iter, counter, accum=3, checkpoint=None, margins=None):
    configs = {"accum_grad": accum, "log_batch_interval": 1000, "enable_amp": False,
               "dataset_args": {"frontend": "fbank", "cmvn": False}}
    if checkpoint:
        configs["checkpoint"] = str(checkpoint)

    def crit(out, tgt):
        counter["since_zero"] += 1
        return nn.functional.cross_entropy(out, tgt)

    executor.run_epoch(_loader(epoch_iter), epoch_iter, model, crit, opt, sched, _Margin(margins),
                       epoch, LOG, None, "cpu", configs)


def _new(counter):
    model = _Wrap()
    opt = _Spy(model.parameters(), counter)
    sched = CosineAnnealingWarmupRestartsFix(opt, first_cycle_steps=100, max_lr=0.1,
                                             min_lr=0.01, warmup_steps=10)
    return model, opt, sched


def _st(opt):
    return getattr(opt, executor._ATTR)


def test_fresh_run_windows_span_epochs():
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    for epoch in (1, 2):
        _run(model, opt, sched, epoch, 5, counter)
    assert opt.windows == [3, 3, 3]  # 10 mini-batches, accum 3: updates at 3, 6, 9
    assert _st(opt)["updates"] == 3
    assert not hasattr(executor, "_STATE")


def test_runs_keep_their_own_state():
    """A -> B -> A in one process: each run continues its own counters."""
    ca, cb = {"since_zero": 0}, {"since_zero": 0}
    a, b = _new(ca), _new(cb)
    _run(*a, 1, 5, ca)
    _run(*b, 1, 4, cb)
    _run(*a, 2, 5, ca)
    assert a[1].windows == [3, 3, 3] and _st(a[1])["updates"] == 3
    assert b[1].windows == [3] and _st(b[1])["updates"] == 1


def test_state_does_not_outlive_the_run():
    import gc
    import weakref

    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    _run(model, opt, sched, 1, 5, counter)
    refs = weakref.ref(model), weakref.ref(opt)
    del model, opt, sched
    gc.collect()
    assert refs[0]() is None and refs[1]() is None


def test_resume_restarts_window_and_uses_sidecar(tmp_path, monkeypatch):
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    # epoch 1: the first update is skipped (non-finite norm), the second is done;
    # 7 mini-batches, accum 3: 2 windows + 1 pending mini-batch
    norms = iter([float("inf"), 1.0])
    real_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda p, max_norm: (real_clip(p, max_norm), torch.tensor(next(norms)))[1])
    _run(model, opt, sched, 1, 7, counter)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", real_clip)
    assert opt.windows == [3] and _st(opt)["updates"] == 1
    ckpt = tmp_path / "model_1.pt"
    torch.save(model.module.state_dict(), ckpt)
    executor.save_progress(model.module, str(ckpt))
    prog = json.loads((tmp_path / "model_1.c2dst.json").read_text())
    assert prog == {"epoch": 1, "updates": 1, "accum_grad": 3, "minibatches": 7, "pending": 1}

    # resume at epoch 2 with new objects: 1 update (not 7 // 3 = 2), full first window
    model, opt, sched = _new(counter)
    counter["since_zero"] = 0
    _run(model, opt, sched, 2, 7, counter, checkpoint=ckpt)
    assert opt.windows == [3, 3]
    assert _st(opt)["updates"] == 3


def test_resume_with_another_accum_grad_keeps_the_updates(tmp_path, caplog):
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    ckpt = tmp_path / "model_1.pt"
    (tmp_path / "model_1.c2dst.json").write_text(json.dumps(
        {"epoch": 1, "updates": 5, "accum_grad": 2, "minibatches": 12, "pending": 0}))
    with caplog.at_level(logging.INFO):
        _run(model, opt, sched, 2, 12, counter, accum=4, checkpoint=ckpt)
    assert _st(opt)["updates"] == 5 + 3  # not 12 // 4 + 3
    assert "accum_grad was 2 in that run, it is 4 now" in caplog.text


def test_resume_with_another_epoch_length_keeps_the_minibatches(tmp_path):
    """Epoch 1 on 2 GPUs (12 mini-batches each), then 4 GPUs (6), then 1 GPU (24)."""
    counter = {"since_zero": 0}
    want = 0
    for epoch, epoch_iter in ((1, 12), (2, 6), (3, 24)):
        model, opt, sched = _new(counter)  # a new process
        counter["since_zero"] = 0
        margins = []
        _run(model, opt, sched, epoch, epoch_iter, counter, accum=5, margins=margins,
             checkpoint=tmp_path / f"model_{epoch - 1}.pt" if epoch > 1 else None)
        executor.save_progress(model.module, str(tmp_path / f"model_{epoch}.pt"))
        want += epoch_iter
        prog = json.loads((tmp_path / f"model_{epoch}.c2dst.json").read_text())
        assert prog["minibatches"] == want and prog["pending"] == epoch_iter % 5
        # the margin schedule counts in epochs of the present length
        assert margins == list(range((epoch - 1) * epoch_iter, epoch * epoch_iter, 5))
    assert prog["updates"] == 12 // 5 + 6 // 5 + 24 // 5
    # a second epoch of the same run adds its own mini-batches
    _run(model, opt, sched, 4, 24, counter, accum=5)
    assert getattr(model.module, executor.PROGRESS_ATTR)["minibatches"] == want + 24


def test_sidecar_of_another_epoch_is_ignored(tmp_path, caplog):
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    (tmp_path / "model_1.c2dst.json").write_text(json.dumps(
        {"epoch": 3, "updates": 5, "accum_grad": 3, "minibatches": 21, "pending": 0}))
    with caplog.at_level(logging.WARNING):
        _run(model, opt, sched, 2, 7, counter, checkpoint=tmp_path / "model_1.pt")
    assert "is for epoch 3, not 1" in caplog.text
    assert _st(opt)["updates"] == 7 // 3 + 2


def test_resume_without_sidecar_falls_back(tmp_path, caplog):
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    with caplog.at_level(logging.WARNING):
        _run(model, opt, sched, 2, 7, counter, checkpoint=tmp_path / "model_1.pt")
    assert "no progress file" in caplog.text
    assert opt.windows == [3, 3] and _st(opt)["updates"] == 7 // 3 + 2


class _FakeScaler:
    """An enabled GradScaler stand-in for CPU: records step / update calls."""

    def __init__(self, *a, **k):
        self.steps, self.updates = 0, 0

    def is_enabled(self):
        return True

    def scale(self, x):
        return x

    def unscale_(self, opt):
        pass

    def step(self, opt):
        self.steps += 1
        return opt.step()

    def update(self):
        self.updates += 1

    def get_scale(self):
        return 1.0


def test_nonfinite_norm_skips_step_with_enabled_scaler(monkeypatch):
    counter = {"since_zero": 0}
    model, opt, sched = _new(counter)
    monkeypatch.setattr(executor.torch.amp, "GradScaler", _FakeScaler)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda *a, **k: torch.tensor(float("inf")))
    lr0 = opt.param_groups[0]["lr"]
    _run(model, opt, sched, 1, 6, counter)
    assert opt.windows == []  # the optimizer never stepped
    scaler = _st(opt)["scaler"]
    assert scaler.steps == 0
    assert scaler.updates == 2  # the scale is still updated (backs off on inf)
    assert _st(opt)["updates"] == 0
    assert opt.param_groups[0]["lr"] == lr0
    assert all(p.grad is None for p in model.parameters())


def test_train_launcher_writes_sidecar(tmp_path):
    pytest.importorskip("fire")
    pytest.importorskip("wespeaker")
    from c2dst.wespeaker import train as c2train

    c2train.patch()
    model = _Core()
    setattr(model, executor.PROGRESS_ATTR, {"epoch": 3, "updates": 9, "accum_grad": 3,
                                            "minibatches": 30, "pending": 0})
    c2train._train.save_checkpoint(model, str(tmp_path / "model_3.pt"))
    assert (tmp_path / "model_3.pt").exists()
    assert json.loads((tmp_path / "model_3.c2dst.json").read_text())["updates"] == 9


def _epoch(batches, epoch_iter, **over):
    model, opt, sched = _new({"since_zero": 0})
    configs = dict({"accum_grad": 1, "log_batch_interval": 1000, "enable_amp": False,
                    "dataset_args": {"frontend": "fbank", "cmvn": False}}, **over)
    executor.run_epoch(_loader(batches), epoch_iter, model, nn.functional.cross_entropy, opt,
                       sched, _Margin(), 1, LOG, None, "cpu", configs)
    return model


@pytest.mark.parametrize("batches", [0, 3])
def test_loader_that_ends_early_raises(batches):
    with pytest.raises(RuntimeError, match=f"ended after {batches} of 5 mini-batches"):
        _epoch(batches, 5)
    assert getattr(_epoch(6, 5).module, executor.PROGRESS_ATTR)["minibatches"] == 5


@pytest.mark.parametrize("epoch_iter,over,msg", [
    (0, {}, "epoch_iter is 0"), (5, {"accum_grad": 0}, "accum_grad is 0"),
    (5, {"accum_grad": -2}, "accum_grad is -2"),
    (5, {"log_batch_interval": 0}, "log_batch_interval is 0")])
def test_lengths_below_one_raise(epoch_iter, over, msg):
    with pytest.raises(ValueError, match=msg):
        _epoch(5, epoch_iter, **over)


def _amp_rank(rank, natives, init, out):
    """One gloo process whose GPU has native bf16 or not."""
    import c2dst.amp

    c2dst.amp.native_bf16 = lambda device=None: natives[rank]
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank,
                                         world_size=len(natives))
    dtype = executor.amp_dtype({"enable_amp": True}, "cpu")
    with open(f"{out}/{rank}", "w") as f:
        f.write(str(dtype))
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("natives,want", [((True, False), "torch.float16"),
                                          ((True, True), "torch.bfloat16")])
def test_amp_dtype_is_the_same_on_every_rank(tmp_path, natives, want):
    import torch.multiprocessing as mp

    mp.spawn(_amp_rank, args=(natives, f"file://{tmp_path}/init", str(tmp_path)), nprocs=2)
    assert [(tmp_path / str(r)).read_text() for r in range(2)] == [want] * 2


@pytest.mark.parametrize("name", ["bfloat", "fp32", None])
def test_unknown_amp_dtype_raises(name):
    with pytest.raises(ValueError, match="amp_dtype must be auto, bfloat16 or float16, not"):
        executor.amp_dtype({"enable_amp": True, "amp_dtype": name}, "cpu")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
