# The skeleton of run_epoch (meters, progress table, batch preparation) follows WeSpeaker's
# wespeaker/utils/executor.py (Apache-2.0):
#   Copyright (c) 2021 Hongji Wang (jijijiang77@gmail.com)
#                 2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
"""Replacement for wespeaker.utils.executor.run_epoch with ESPnet's update rule.

Differences from WeSpeaker's run_epoch (same call signature, so
c2dst.wespeaker.train swaps it into wespeaker.bin.train):

* gradient accumulation: ``accum_grad`` (top-level config key, default 1)
  mini-batches per optimizer update; the loss is divided by accum_grad before
  backward, and DDP all-reduces only on the last mini-batch of an update
  (``no_sync`` on the others).  Mini-batches are counted across epochs, so an
  update can span an epoch boundary.  After a resume (``--checkpoint``) the
  count restarts: the first update uses a full accum_grad window.
* run state (GradScaler, update counter, accumulation position) lives on the
  optimizer object, so each run keeps its own and nothing outlives the
  caller's optimizer.  c2dst.wespeaker.train writes ``model_<epoch>.c2dst.json``
  next to every checkpoint (successful updates, mini-batches consumed, the
  mini-batches of the unfinished update); a resume from that checkpoint
  restores the update count from it, so the LR position does not count updates
  that were skipped or dropped.  Without the file the count is recomputed from
  the epoch number (with a warning).
* ``grad_clip`` (default 9999, ESPnet's value): clip_grad_norm_ on the unscaled
  gradients; a non-finite norm skips the update (and the LR step), as in ESPnet.
  Unlike ESPnet's trainer, the optimizer is then not stepped through the
  GradScaler at all (ESPnet calls scaler.step, which steps AdamW when every
  gradient is finite and only the total norm overflowed).
* AMP (``enable_amp: true``): bfloat16 autocast when the GPUs of all ranks have native
  bf16, float16 autocast with GradScaler on all ranks otherwise (``amp_dtype: bfloat16 |
  float16`` forces one).  ``enable_amp: false``: float32.
* the LR scheduler is stepped once per optimizer update, the margin scheduler
  once per update with the mini-batch index of the update's first mini-batch.
* every ``log_batch_interval`` mini-batches one line with the interval means
  of loss, grad_norm and lr (lr read after each update's scheduler step), the
  quantities ESPnet's trainer logs, followed by WeSpeaker's table row.
* an ``epoch_iter``, ``accum_grad`` or ``log_batch_interval`` below 1 raises ValueError; a
  data loader that ends before ``epoch_iter`` mini-batches raises RuntimeError.
"""
import contextlib
import json
import math
import os
import re

import tableprint as tp
import torch
import torchnet as tnt

_ATTR = "_c2dst_run_state"  # on the optimizer: this run's GradScaler and counters
PROGRESS_ATTR = "_c2dst_progress"  # on the model: counters after the last epoch


def progress_path(checkpoint: str) -> str:
    """model_<epoch>.pt -> model_<epoch>.c2dst.json"""
    return re.sub(r"\.pt$", "", checkpoint) + ".c2dst.json"


def _resumed_progress(configs, epoch, epoch_iter, accum, logger):
    """(updates done, mini-batches consumed) before ``epoch``: from the checkpoint's sidecar if
    there is one.  epoch_iter depends on the number of GPUs, so the mini-batches of an earlier
    run cannot be computed from this run's."""
    before = (epoch - 1) * epoch_iter
    fallback = before // accum
    ckpt = configs.get("checkpoint")
    if epoch == 1 or not ckpt:
        return fallback, before
    side = progress_path(ckpt)
    if os.path.exists(side):
        with open(side) as f:
            prog = json.load(f)
        if prog.get("epoch") == epoch - 1:
            logger.info("c2dst executor: resuming with %d updates from %s (%d mini-batches "
                        "of an unfinished update dropped)", prog["updates"], side,
                        prog.get("pending", 0))
            if prog.get("accum_grad") != accum:  # the updates done are the same
                logger.info("c2dst executor: accum_grad was %s in that run, it is %d now",
                            prog.get("accum_grad"), accum)
            return int(prog["updates"]), int(prog.get("minibatches", before))
        logger.warning("c2dst executor: %s is for epoch %s, not %d; ignoring it", side,
                       prog.get("epoch"), epoch - 1)
    logger.warning("c2dst executor: no progress file %s; assuming %d updates (every "
                   "earlier update done, none skipped or dropped)", side, fallback)
    return fallback, before


def amp_dtype(configs, device="cuda"):
    """Autocast dtype of this run (None: float32), the same on every rank: ``auto`` is
    bfloat16 only if the GPU of every rank has native bf16.  ``device`` holds the tensor of
    the all-reduce that finds this out."""
    if not configs.get("enable_amp", False):
        return None
    name = configs.get("amp_dtype", "auto")
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16"):
        return torch.float16
    if name != "auto":
        raise ValueError(f"amp_dtype must be auto, bfloat16 or float16, not {name!r}")
    from c2dst.amp import native_bf16

    native = native_bf16()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        flag = torch.tensor([int(native)], device=device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        native = bool(flag.item())
    return torch.bfloat16 if native else torch.float16


def _state(configs, optimizer, scheduler, epoch, epoch_iter, accum, logger, device):
    st = getattr(optimizer, _ATTR, None)
    if st is None:  # first epoch of a run (a new optimizer object)
        dtype = amp_dtype(configs, device)
        updates, minibatches = _resumed_progress(configs, epoch, epoch_iter, accum, logger)
        st = {"dtype": dtype,
              "scaler": torch.amp.GradScaler("cuda", enabled=dtype == torch.float16),
              # the gradients of an unfinished update are not in a checkpoint, so the
              # accumulation window restarts at the first mini-batch of this run
              "start_iter": (epoch - 1) * epoch_iter,
              "minibatches_before": minibatches,  # consumed by the runs before this one
              "updates": updates}
        setattr(optimizer, _ATTR, st)
        scheduler.step(st["updates"])
        logger.info(
            "c2dst executor: accum_grad=%d, grad_clip=%s, autocast=%s, GradScaler=%s, "
            "updates so far=%d", accum, configs.get("grad_clip", 9999), dtype,
            st["scaler"].is_enabled(), st["updates"])
    return st


def run_epoch(dataloader, epoch_iter, model, criterion, optimizer, scheduler,
              margin_scheduler, epoch, logger, scaler, device, configs):
    accum = int(configs.get("accum_grad", 1))
    grad_clip = float(configs.get("grad_clip", 9999))
    log_interval = configs["log_batch_interval"]
    if epoch_iter < 1:
        raise ValueError(f"epoch_iter is {epoch_iter}: an epoch has no full batch per GPU. Use "
                         "more training utterances, fewer GPUs or a smaller "
                         "dataloader_args.batch_size (or raise dataset_args.sample_num_per_epoch)")
    for key, value in (("accum_grad", accum), ("log_batch_interval", log_interval)):
        if value < 1:
            raise ValueError(f"{key} is {value}; set it to 1 or more in the config")
    st = _state(configs, optimizer, scheduler, epoch, epoch_iter, accum, logger, device)
    dtype, scaler = st["dtype"], st["scaler"]
    autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype is not None \
        else contextlib.nullcontext

    model.train()
    loss_meter = tnt.meter.AverageValueMeter()
    acc_meter = tnt.meter.ClassErrorMeter(accuracy=True)
    win = {"loss": [], "grad_norm": [], "lr": [], "skipped": 0}

    frontend_type = configs["dataset_args"].get("frontend", "fbank")
    i = None
    for i, batch in enumerate(dataloader):
        cur_iter = (epoch - 1) * epoch_iter + i
        win_iter = cur_iter - st["start_iter"]  # position in the accumulation windows
        last = (win_iter + 1) % accum == 0
        if win_iter % accum == 0:
            margin_scheduler.step(cur_iter)

        targets = batch["label"].long().to(device)
        sync = model.no_sync if (not last and hasattr(model, "no_sync")) \
            else contextlib.nullcontext
        with sync():
            if frontend_type == "fbank":
                features = batch["feat"].float().to(device)
            else:
                wavs = batch["wav"].squeeze(1).float().to(device)
                wavs_len = torch.LongTensor([wavs.shape[1]]).repeat(wavs.shape[0]).to(device)
                with autocast():
                    features, _ = model.module.frontend(wavs, wavs_len)
            with autocast():
                if configs["dataset_args"].get("cmvn", True):
                    from wespeaker.dataset.dataset_utils import apply_cmvn

                    features = apply_cmvn(features,
                                          **configs["dataset_args"].get("cmvn_args", {}))
                if configs["dataset_args"].get("spec_aug", False):
                    from wespeaker.dataset.dataset_utils import spec_aug

                    features = spec_aug(features, **configs["dataset_args"]["spec_aug_args"])
                outputs = model(features)
                embeds = outputs[-1] if isinstance(outputs, tuple) else outputs
                if isinstance(outputs, tuple) and len(outputs) == 3:
                    outputs = model.module.projection(embeds, outputs[1], targets)
                else:
                    outputs = model.module.projection(embeds, targets)
                if isinstance(outputs, tuple):
                    outputs, loss = outputs
                else:
                    loss = criterion(outputs, targets)
            scaler.scale(loss / accum).backward()

        loss_value = loss.item()
        loss_meter.add(loss_value)
        win["loss"].append(loss_value)
        acc_meter.add(outputs.detach().float().cpu().numpy(), targets.cpu().numpy())

        if last:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            if torch.isfinite(grad_norm):
                scaler.step(optimizer)
                scaler.update()
                st["updates"] += 1
                scheduler.step(st["updates"])
                win["grad_norm"].append(grad_norm.item())
            else:
                logger.warning(f"grad norm {grad_norm}: skipping update")
                win["skipped"] += 1
                if scaler.is_enabled():
                    scaler.update()  # no optimizer step; backs off the scale on inf/nan
            optimizer.zero_grad(set_to_none=True)
            win["lr"].append(scheduler.get_lr())

        if (i + 1) % log_interval == 0:
            mean = lambda v: sum(v) / len(v) if v else math.nan  # noqa: E731
            logger.info(
                f"{epoch}epoch:train:{i + 2 - log_interval}-{i + 1}batch: "
                f"loss={mean(win['loss']):.4f}, grad_norm={mean(win['grad_norm']):.4f}, "
                f"lr={mean(win['lr']):.4e}, margin={margin_scheduler.get_margin():.3f}, "
                f"updates={st['updates']}, skipped={win['skipped']}, "
                f"loss_scale={scaler.get_scale() if scaler.is_enabled() else 1.0:.1f}")
            logger.info(tp.row((epoch, i + 1, scheduler.get_lr(),
                                margin_scheduler.get_margin()) +
                               (loss_meter.value()[0], acc_meter.value()[0]),
                               width=10, style="grid"))
            win = {"loss": [], "grad_norm": [], "lr": [], "skipped": 0}

        if (i + 1) == epoch_iter:
            break

    if i is None or i + 1 < epoch_iter:
        raise RuntimeError(f"epoch {epoch}: the data loader ended after "
                           f"{0 if i is None else i + 1} of {epoch_iter} mini-batches. WeSpeaker's "
                           "training data set repeats its list, so check the data list and the "
                           "worker errors in the log")
    logger.info(tp.row((epoch, i + 1, scheduler.get_lr(), margin_scheduler.get_margin()) +
                       (loss_meter.value()[0], acc_meter.value()[0]), width=10, style="grid"))
    consumed = (epoch - 1) * epoch_iter + i + 1 - st["start_iter"]  # by this run
    # read by c2dst.wespeaker.train's save_checkpoint wrapper
    setattr(getattr(model, "module", model), PROGRESS_ATTR, {
        "epoch": epoch, "updates": st["updates"], "accum_grad": accum,
        "minibatches": st["minibatches_before"] + consumed, "pending": consumed % accum})


def save_progress(model, checkpoint: str):
    """Write the sidecar of ``checkpoint`` from the model's last run_epoch."""
    prog = getattr(model, PROGRESS_ATTR, None)
    if prog is None:
        return
    path = progress_path(checkpoint)
    with open(path + ".tmp", "w") as f:
        json.dump(prog, f)
    os.replace(path + ".tmp", path)
