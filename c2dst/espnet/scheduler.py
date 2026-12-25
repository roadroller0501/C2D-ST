# Adapted from https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup
# via ESPnet (espnet2/schedulers/cosine_anneal_warmup_restart.py), as modified in
# the ESPnet 202402 tree the paper was trained with.  The original is under the MIT
# License (also in THIRD_PARTY_NOTICES.md at the repository root):
#
# MIT License
#
# Copyright (c) 2022 Naoki Katsura
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Scheduler ``cosineannealingwarmuprestartsfix``: linear warm-up from min_lr to
max_lr, then cosine decay to min_lr; restarts with cycle_mult / gamma.  Stepped
once per optimizer update.  Unlike ESPnet's ``CosineAnnealingWarmupRestarts``,
every param group starts at min_lr (not at the optimizer's lr)."""
import math

import torch
from torch.optim.lr_scheduler import _LRScheduler

from espnet2.schedulers.abs_scheduler import AbsBatchStepScheduler


class CosineAnnealingWarmupRestartsFix(_LRScheduler, AbsBatchStepScheduler):
    """
    optimizer: wrapped optimizer
    first_cycle_steps: first cycle length (updates)
    cycle_mult: cycle length multiplier after each restart
    max_lr: first cycle's peak lr
    min_lr: minimum lr (also the lr at update 0)
    warmup_steps: linear warm-up length (updates)
    gamma: max_lr decay per cycle
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 0.1,
        min_lr: float = 0.001,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1,
    ):
        assert warmup_steps < first_cycle_steps
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.base_max_lr = max_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma
        self.cur_cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = -1
        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self):
        if self.step_in_cycle == -1:
            return self.base_lrs
        if self.step_in_cycle < self.warmup_steps:
            return [
                (self.max_lr - base_lr) * self.step_in_cycle / self.warmup_steps + base_lr
                for base_lr in self.base_lrs
            ]
        return [
            base_lr + (self.max_lr - base_lr) * (
                1 + math.cos(math.pi * (self.step_in_cycle - self.warmup_steps)
                             / (self.cur_cycle_steps - self.warmup_steps))
            ) / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch=None):
        self.step_in_cycle = self.step_in_cycle + 1
        if self.step_in_cycle >= self.cur_cycle_steps:
            self.cycle += 1
            self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
            self.cur_cycle_steps = int(self.cur_cycle_steps * self.cycle_mult)
        self.max_lr = self.base_max_lr * (self.gamma ** self.cycle)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr
