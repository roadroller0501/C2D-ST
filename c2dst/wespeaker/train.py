"""wespeaker/bin/train.py with C2D-ST registered and ESPnet's update rule
(same arguments; extra config keys: accum_grad, grad_clip, amp_dtype,
dataset_args.chunk_samples, dataset_args.espnet_aug).

    torchrun --nproc_per_node=4 -m c2dst.wespeaker.train --config conf/c2dst_pretrain.yaml ...

Nothing in the WeSpeaker tree is edited; names are replaced in the running process:
  * in wespeaker.bin.train: run_epoch, Dataset, save_checkpoint (it also writes
    model_<epoch>.c2dst.json with the update count) and load_checkpoint (--checkpoint and
    model_init must have every tensor of a C2D-ST model);
  * by c2dst.wespeaker.register(): get_speaker_model and get_projection (in every loaded
    wespeaker module), the frontend melspec_torch_fix, torch.optim.C2DSTAdamW, the scheduler
    CosineAnnealingWarmupRestartsFix, and torchaudio.sox_effects when torchaudio lacks it.
"""
import fire

import wespeaker.bin.train as _train

from c2dst.wespeaker import register
from c2dst.wespeaker.augment import wrap_dataset
from c2dst.wespeaker.checkpoint import checked
from c2dst.wespeaker.executor import run_epoch, save_progress


def _save_checkpoint_with_progress(save_checkpoint):
    def wrapped(model, path):
        save_checkpoint(model, path)
        save_progress(getattr(model, "module", model), path)  # model_<epoch>.c2dst.json
    return wrapped


def patch():
    register()
    if not getattr(_train, "_c2dst_patched", False):
        _train.run_epoch = run_epoch
        _train.Dataset = wrap_dataset(_train.Dataset)
        _train.save_checkpoint = _save_checkpoint_with_progress(_train.save_checkpoint)
        _train.load_checkpoint = checked(_train.load_checkpoint)
        _train._c2dst_patched = True


if __name__ == "__main__":
    patch()
    fire.Fire(_train.train)
