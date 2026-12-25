"""ESPnet's ``cosineannealingwarmuprestartsfix`` with WeSpeaker's scheduler interface.

The LR is a function of the number of optimizer updates done so far, exactly as
in c2dst/espnet/scheduler.py stepped by ESPnet's trainer: update 0 runs at
min_lr, update k (k < warmup_steps) at min_lr + (max_lr - min_lr) * k / warmup_steps,
then a cosine down to min_lr at first_cycle_steps; restarts with cycle_mult /
gamma.  ``first_cycle_steps`` and ``warmup_steps`` count optimizer updates (one
update = accum_grad mini-batches), as in the ESPnet configs.

With ``warmup_steps: 0`` update 0 also runs at min_lr and the cosine starts at
update 1, as in ESPnet (its scheduler sets every group to min_lr after its own
first step).  ``cycle_mult`` must be >= 1.

The schedule follows c2dst/espnet/scheduler.py, which is adapted from
https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup (MIT License,
Copyright (c) 2022 Naoki Katsura; the notice is in c2dst/espnet/scheduler.py and
THIRD_PARTY_NOTICES.md).

c2dst.wespeaker.executor calls ``step(n)`` after the n-th successful update.
WeSpeaker passes ``num_epochs``, ``epoch_iter`` and ``scale_ratio``; they are
ignored (the LR does not follow the batch size).
"""
import math


def cosine_warmup_lr(update: int, first_cycle_steps: int, max_lr: float, min_lr: float,
                     warmup_steps: int, cycle_mult: float = 1.0, gamma: float = 1.0) -> float:
    """LR for optimizer update ``update`` (0-based)."""
    if cycle_mult < 1:
        raise ValueError(f"cycle_mult must be >= 1, got {cycle_mult}")
    if update == 0:  # ESPnet: init_lr() sets min_lr after the scheduler's first step
        return min_lr
    s, cur, cycle = int(update), int(first_cycle_steps), 0
    while s >= cur:
        s -= cur
        cycle += 1
        cur = int(cur * cycle_mult)
    peak = max_lr * gamma ** cycle
    if s < warmup_steps:
        return (peak - min_lr) * s / warmup_steps + min_lr
    return min_lr + (peak - min_lr) * (
        1 + math.cos(math.pi * (s - warmup_steps) / (cur - warmup_steps))) / 2


class CosineAnnealingWarmupRestartsFix:
    def __init__(self, optimizer, first_cycle_steps: int, max_lr: float, min_lr: float,
                 warmup_steps: int, cycle_mult: float = 1.0, gamma: float = 1.0,
                 **unused):
        if not 0 <= warmup_steps < first_cycle_steps:
            raise ValueError(f"need 0 <= warmup_steps < first_cycle_steps, got "
                             f"{warmup_steps}, {first_cycle_steps}")
        if cycle_mult < 1:
            raise ValueError(f"cycle_mult must be >= 1, got {cycle_mult}")
        self.optimizer = optimizer
        self.first_cycle_steps = int(first_cycle_steps)
        self.cycle_mult = float(cycle_mult)
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.gamma = float(gamma)
        self.num_updates = 0
        self.step(0)

    def lr_at(self, update: int) -> float:
        return cosine_warmup_lr(update, self.first_cycle_steps, self.max_lr, self.min_lr,
                                self.warmup_steps, self.cycle_mult, self.gamma)

    def step(self, num_updates=None):
        """Set the LR for the next update, given the number of updates done."""
        if num_updates is not None:
            self.num_updates = int(num_updates)
        lr = self.lr_at(self.num_updates)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]
