# Adapted from the ESPnet (Apache 2.0) 202402 tree the paper was trained with
# (espnet2/train/spk_trainer.py SpkTrainer.extract_embed).
"""Speaker embedding extractor installed by ``c2dst.espnet.spk_embed_extract``.

Compared with the stock ESPnet >= 202409 extractor it
  * reads plain utterance lists (wav.scp) as well as trial pairs (speech, speech2)
  * runs under bf16 autocast when ``use_amp`` is set and the model runs on a GPU
    with native bf16 (sm80+); otherwise fp32
  * groups ``valid_batch_size`` utterances per forward pass, also across iterator
    batches, and refuses a group of utterances with different lengths (full-length
    mode, ``target_duration < 0``): they would be cut to the shortest one.  (Within
    one iterator batch ESPnet's collate already fails on different lengths.)
  * saves raw projector outputs (not L2-normalised: QMF uses their norms)
"""
import os
from typing import Dict, Iterable

import numpy as np
import torch

from espnet2.torch_utils.device_funcs import to_device


def _bf16_native(model) -> bool:
    """The model is on a CUDA device with native bf16 (c2dst.amp.native_bf16)."""
    from c2dst.amp import native_bf16

    return native_bf16(next(model.parameters()).device)


@torch.no_grad()
def extract_embed(
    cls,
    model: torch.nn.Module,
    iterator: Iterable[Dict[str, torch.Tensor]],
    reporter,
    options,
    distributed_option,
    output_dir: str,
    custom_bs: int,
    average: bool = False,
) -> None:
    if custom_bs < 1:
        raise ValueError(f"per-process batch size {custom_bs} < 1 (valid_batch_size // ngpu)")
    device = "cuda" if options.ngpu > 0 else "cpu"
    use_bf16 = bool(options.use_amp) and device == "cuda" and _bf16_native(model)
    if distributed_option.distributed:
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank, world_size = 0, 1

    model.eval()
    spk_embd_dic = {}
    seen = set()
    utt_id_list, speech_list = [], []
    task_token = None

    def flush():
        # (n_utt, n_crops, samples) -> one forward pass over all crops
        lengths = {s.shape[-1] for s in speech_list}
        if len(lengths) > 1:
            raise ValueError(
                f"utterances of different lengths ({min(lengths)}-{max(lengths)} samples) "
                f"in one forward pass ({utt_id_list[0]} ...): they would be cut to the "
                "shortest; use --valid_batch_size 1 for full-length extraction")
        speech = torch.stack(list(speech_list), dim=0)
        n_utt, n_crop = speech.size(0), speech.size(1)
        speech = to_device(speech.flatten(0, 1), device)
        task_tokens = None
        if task_token is not None:
            task_tokens = to_device(task_token.repeat(speech.size(0)), device).unsqueeze(1)
        with torch.autocast(device, enabled=use_bf16, dtype=torch.bfloat16):
            embds = model(speech=speech, spk_labels=None, extract_embd=True,
                          task_tokens=task_tokens)
        embds = embds.to(torch.float32).view(n_utt, n_crop, -1)
        for uid, e in zip(utt_id_list, embds):
            spk_embd_dic[uid] = (e.mean(0) if average else e).cpu().numpy()

    idx = 0
    for utt_ids, batch in iterator:
        assert isinstance(batch, dict), type(batch)
        if "task_tokens" in batch:
            task_token = batch["task_tokens"][0]
        if "speech2" in batch:  # trial pairs "enroll*test"
            items = []
            for uid, s1, s2 in zip(utt_ids, batch["speech"], batch["speech2"]):
                u1, u2 = uid.split("*")
                items += [(u1, s1), (u2, s2)]
        else:
            items = zip(utt_ids, batch["speech"])
        for uid, speech in items:
            if uid in seen:
                continue
            seen.add(uid)
            if idx % world_size == rank:
                utt_id_list.append(uid)
                speech_list.append(speech)
            if len(utt_id_list) == custom_bs:
                flush()
                utt_id_list, speech_list = [], []
            idx += 1
    if utt_id_list:
        flush()

    os.makedirs(output_dir, exist_ok=True)
    np.savez(output_dir + f"/embeddings{rank}", **spk_embd_dic)
