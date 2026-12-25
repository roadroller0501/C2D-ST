# Adapted from the ESPnet (Apache 2.0) 202402 tree the paper was trained with
# (espnet2/samplers/random_sampler.py, espnet2/iterators/random_iter_factory.py,
# AbsTask.build_random_iter_factory); upstream ESPnet never had them.
"""``iterator_type: random``.

Each epoch is one random permutation of all training utterances, re-seeded with
the epoch index and cut into batches of ``batch_size`` (the last incomplete
batch is dropped).  ``num_iters_per_epoch`` then slices that stream the same way
ESPnet's sequence iterator does.  Needs ``category2utt`` (= spk2utt) next to the
first training data file; spk.sh writes it.

``num_iters_per_epoch`` must equal the number of batches of one pass,
floor(utterances / batch_size), as in the paper's configs.  A larger value would
repeat utterances within an epoch (and run past the LR schedule), so build_iter
raises.  A smaller value (a partial epoch) is supported for a single epoch only:
from epoch 2 on the permutation of the epoch would be sliced at the offset of a
different permutation, so build_iter raises then.

DataLoader worker seeds are ``epoch + seed + worker_id + 1000003 * rank``: on one
GPU (rank 0) as in the paper's code, which used the same worker seeds on every
rank; the batch permutation stays shared across ranks.
"""
import logging
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from espnet2.fileio.read_text import read_2columns_text
from espnet2.iterators.abs_iter_factory import AbsIterFactory
from espnet2.samplers.abs_sampler import AbsSampler
from espnet2.train.dataset import ESPnetDataset


class RandomSampler(AbsSampler):
    def __init__(self, batch_size: int, category2utt_file: str, epoch: int = 1, **kwargs):
        assert batch_size > 0
        random.seed(epoch)
        self.batch_size = batch_size

        category2utt = read_2columns_text(category2utt_file)
        categories = list(category2utt.keys())
        random.shuffle(categories)

        flattened_cats = []
        for cat in categories:
            category2utt[cat] = category2utt[cat].split(" ")
            flattened_cats.extend([cat] * len(category2utt[cat]))
            random.shuffle(category2utt[cat])

        rand_idx = list(range(len(flattened_cats)))
        random.shuffle(rand_idx)

        self.batch_list = []
        current_batch = []
        for idx in rand_idx:
            current_batch.append(category2utt[flattened_cats[idx]].pop())
            if len(current_batch) == self.batch_size:
                self.batch_list.append(current_batch)
                current_batch = []

    def __repr__(self):
        return (f"{self.__class__.__name__}(N-batch={len(self)}, "
                f"batch_size={self.batch_size})")

    def __len__(self):
        return len(self.batch_list)

    def __iter__(self):
        return iter(self.batch_list)


class _RawSampler(AbsSampler):
    def __init__(self, batches):
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)

    def generate(self, seed):
        return list(self.batches)


def _worker_init_fn(worker_id, base_seed=0, rank=0):
    # the rank term gives each DDP rank its own augmentation / crop draws
    seed = base_seed + worker_id + 1000003 * rank
    random.seed(seed)
    np.random.seed(seed)


def _rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _split_for_rank(batches, distributed):
    if not distributed:
        return batches
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    for batch in batches:
        if len(batch) < world_size:
            raise RuntimeError(f"The batch-size must be equal or more than world_size: "
                               f"{len(batch)} < {world_size}")
    return [batch[rank::world_size] for batch in batches]


class RandomIterFactory(AbsIterFactory):
    def __init__(self, dataset, batches, num_iters_per_epoch=None, seed=0,
                 sampler_args=None, shuffle=False, num_workers=0, collate_fn=None,
                 pin_memory=False):
        self.sampler = _RawSampler(batches)
        self.dataset = dataset
        self.num_iters_per_epoch = num_iters_per_epoch
        self.sampler_args = sampler_args
        self.shuffle = shuffle
        self.seed = seed
        self.num_workers = num_workers
        self.collate_fn = collate_fn
        self.pin_memory = pin_memory

    def build_iter(self, epoch: int, shuffle: bool = None) -> DataLoader:
        if shuffle is None:
            shuffle = self.shuffle

        if epoch > 1:  # new permutation for this epoch
            self.sampler_args["epoch"] = epoch
            batches = list(RandomSampler(**self.sampler_args))
            if self.sampler_args["num_batches"] is not None:
                batches = batches[: self.sampler_args["num_batches"]]
            self.sampler = _RawSampler(
                _split_for_rank(batches, self.sampler_args["distributed"])
            )

        if self.num_iters_per_epoch is not None:
            N = len(self.sampler)
            if self.num_iters_per_epoch > N:
                raise ValueError(
                    f"num_iters_per_epoch ({self.num_iters_per_epoch}) is larger than the "
                    f"{N} batches of one pass: iterator_type random would repeat utterances "
                    f"within an epoch; set num_iters_per_epoch to {N} (floor(utterances / "
                    f"batch_size))")
            if self.num_iters_per_epoch < N and epoch > 1:
                raise ValueError(
                    f"num_iters_per_epoch ({self.num_iters_per_epoch}) is smaller than the "
                    f"{N} batches of one pass: iterator_type random supports such partial "
                    f"epochs for a single epoch only (epoch {epoch} requested)")
            if self.num_iters_per_epoch < N:
                # epoch 1 only (checked above): the first num_iters_per_epoch batches of
                # the pass of seed + 0.  The paper code also handled later epochs by
                # slicing across passes, which repeated or skipped batches.
                current_batches = self.sampler.generate(self.seed)
                if shuffle:
                    np.random.RandomState(self.seed).shuffle(current_batches)
                batches = current_batches[:self.num_iters_per_epoch]
            else:
                _epoch, _cursor = divmod(self.num_iters_per_epoch * (epoch - 1), N)
                _remain = self.num_iters_per_epoch
                batches = []
                current_batches = self.sampler.generate(_epoch + self.seed)
                if shuffle:
                    np.random.RandomState(_epoch + self.seed).shuffle(current_batches)
                while _remain > 0:
                    _batches = current_batches[_cursor: _cursor + _remain]
                    batches += _batches
                    if _cursor + _remain >= N:
                        _epoch += 1
                        _cursor = 0
                        current_batches = self.sampler.generate(_epoch + self.seed)
                        if shuffle:
                            np.random.RandomState(_epoch + self.seed).shuffle(current_batches)
                    else:
                        _cursor = _cursor + _remain
                    _remain -= len(_batches)
                assert len(batches) == self.num_iters_per_epoch
        else:
            batches = self.sampler.generate(epoch + self.seed)
            if shuffle:
                np.random.RandomState(epoch + self.seed).shuffle(batches)

        kwargs = dict(collate_fn=self.collate_fn) if self.collate_fn is not None else {}
        return DataLoader(
            dataset=self.dataset,
            batch_sampler=batches,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            worker_init_fn=partial(_worker_init_fn, base_seed=epoch + self.seed,
                                   rank=_rank()),
            **kwargs,
        )


def build_random_iter_factory(cls, args, iter_options, mode: str) -> AbsIterFactory:
    dataset = ESPnetDataset(
        iter_options.data_path_and_name_and_type,
        float_dtype=args.train_dtype,
        preprocess=iter_options.preprocess_fn,
        max_cache_size=iter_options.max_cache_size,
        max_cache_fd=iter_options.max_cache_fd,
        allow_multi_rates=iter_options.allow_multi_rates,
    )
    cls.check_task_requirements(dataset, args.allow_variable_data_keys,
                                train=iter_options.train)

    category2utt_file = Path(iter_options.data_path_and_name_and_type[0][0]).parent / "category2utt"
    if not category2utt_file.exists():
        raise ValueError(f"iterator_type random needs {category2utt_file}")

    sampler_args = dict(
        batch_size=iter_options.batch_size,
        category2utt_file=str(category2utt_file),
        epoch=1,
        num_batches=iter_options.num_batches,
        distributed=iter_options.distributed,
    )
    batch_sampler = RandomSampler(**sampler_args)
    batches = list(batch_sampler)
    if iter_options.num_batches is not None:
        batches = batches[: iter_options.num_batches]
    bs_list = [len(batch) for batch in batches]
    logging.info(f"[{mode}] dataset:\n{dataset}")
    logging.info(f"[{mode}] Batch sampler: {batch_sampler}")
    logging.info(f"[{mode}] mini-batch sizes summary: N-batch={len(bs_list)}, "
                 f"mean={np.mean(bs_list):.1f}, min={np.min(bs_list)}, max={np.max(bs_list)}")

    return RandomIterFactory(
        dataset=dataset,
        batches=_split_for_rank(batches, iter_options.distributed),
        seed=args.seed,
        num_iters_per_epoch=iter_options.num_iters_per_epoch,
        sampler_args=sampler_args,
        shuffle=iter_options.train,
        num_workers=args.num_workers,
        collate_fn=iter_options.collate_fn,
        pin_memory=False,
    )


def register_random_iterator(task_cls):
    """Add iterator_type / valid_iterator_type ``random`` to ``task_cls``."""
    if getattr(task_cls, "_c2dst_random_iter", False):
        return
    orig = task_cls.build_iter_factory.__func__

    def build_iter_factory(cls, args, distributed_option, mode, kwargs=None):
        if mode == "valid" and args.valid_iterator_type is not None:
            iterator_type = args.valid_iterator_type
        else:
            iterator_type = args.iterator_type
        if iterator_type != "random":
            return orig(cls, args, distributed_option, mode, kwargs)
        iter_options = cls.build_iter_options(args, distributed_option, mode)
        for k, v in (kwargs or {}).items():
            setattr(iter_options, k, v)
        return build_random_iter_factory(cls, args, iter_options, mode)

    task_cls.build_iter_factory = classmethod(build_iter_factory)
    task_cls._c2dst_random_iter = True
