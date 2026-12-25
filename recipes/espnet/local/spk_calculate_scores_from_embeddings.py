# Trial scoring used for the C2D-ST paper results (in-house ESPnet 202402 tree).
# Unlike stock ESPnet the score is the cosine similarity (stock: negative Euclidean distance).
# Adapted from ESPnet egs2/TEMPLATE/spk1/pyscripts/utils/spk_calculate_scores_from_embeddings.py (Apache-2.0).
# Changed for the release: an output path without a directory part no longer fails.
import os
import sys
from collections import OrderedDict

import numpy as np
import torch


def load_embeddings(embd_dir: str) -> dict:
    embd_dic = OrderedDict(np.load(embd_dir))
    embd_dic2 = {}
    for k, v in embd_dic.items():
        if len(v.shape) == 1:
            v = v[None, :]
        embd_dic2[k] = torch.nn.functional.normalize(
            torch.from_numpy(v), p=2, dim=1
        ).numpy()

    return embd_dic2


def main(args):
    embd_dir = args[0]
    trial_label = args[1]
    out_dir = args[2]

    embd_dic = load_embeddings(embd_dir)
    with open(trial_label, "r") as f:
        lines = f.readlines()
    trial_ids = [line.strip().split(" ")[0] for line in lines]
    labels = [int(line.strip().split(" ")[1]) for line in lines]

    enrolls = [trial.split("*")[0] for trial in trial_ids]
    tests = [trial.split("*")[1] for trial in trial_ids]
    assert len(enrolls) == len(tests) == len(labels)

    scores = []
    for e, t in zip(enrolls, tests):
        enroll = torch.from_numpy(embd_dic[e])
        test = torch.from_numpy(embd_dic[t])
        if len(enroll.size()) == 1:
            enroll = enroll.unsqueeze(0)
            test = test.unsqueeze(0)
        # score = torch.cdist(enroll, test)
        # score = -1.0 * torch.mean(score)
        # Use cosine similarity instead: average cosine across segments
        # Both enroll and test are L2-normalized per load_embeddings
        cos = torch.mm(enroll, test.T)  # [E,T]
        score = cos.mean()
        scores.append(score.item())

    out_parent = os.path.dirname(out_dir)
    if out_parent and not os.path.exists(out_parent):
        os.makedirs(out_parent)
    with open(out_dir, "w") as f:
        for trl, sco, lbl in zip(trial_ids, scores, labels):
            f.write(f"{trl} {sco} {lbl}\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
