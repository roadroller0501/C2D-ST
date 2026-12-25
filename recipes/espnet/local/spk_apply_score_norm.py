# AS-Norm used for the C2D-ST paper results (in-house ESPnet 202402 tree).
# Unlike stock ESPnet it uses cosine similarity to the cohort (stock: negative Euclidean
# distance), runs on CPU, and writes cohort statistics to <output>.cohort_mean.
# Adapted from ESPnet egs2/TEMPLATE/spk1/pyscripts/utils/spk_apply_score_norm.py (Apache-2.0).
# Changed for the release: stops with an error for a cohort of fewer than 2 entries or a
# zero / non-finite cohort std (scores are unchanged otherwise); a typo in a message.
import sys
from collections import OrderedDict

import numpy as np
import torch
import yaml

from espnet2.torch_utils.device_funcs import to_device


def load_embeddings(embd_dir: str):
    embd_dic = OrderedDict(np.load(embd_dir))
    embd_dic_norm = {}
    embd_dic_raw = {}
    for k, v in embd_dic.items():
        if len(v.shape) == 1:
            v = v[None, :]
        v_tensor = torch.from_numpy(v)
        embd_dic_raw[k] = v_tensor.squeeze()
        embd_dic_norm[k] = torch.nn.functional.normalize(
            v_tensor, p=2, dim=1
        ).squeeze()

    return embd_dic_norm, embd_dic_raw


def load_yaml(yamlfile):
    with open(yamlfile, "r") as stream:
        try:
            data = yaml.safe_load(stream)
            return data
        except yaml.YAMLError as exc:
            print(exc)


def main(args):
    org_scores = args[0]
    org_embds = args[1]
    cohort_embds = args[2]
    utt2spk = args[3]
    out_dir = args[4]
    cfg = load_yaml(args[5])
    ngpu = int(args[6])
    compute_device = "cpu"
    print("args,", args)
    print("cfg,", cfg)
    if ngpu > 0:
        print("ngpu > 0 was requested, but score normalization is forced to CPU.")

    with open(org_scores) as f:
        org_scores = f.readlines()
    with open(utt2spk) as f:
        utt2spk = f.readlines()
    utt2spk = {
        line.strip().split(" ")[0]: line.strip().split(" ")[1] for line in utt2spk
    }
    org_embds, org_embds_raw = load_embeddings(org_embds)
    cohort_embds, cohort_embds_raw = load_embeddings(cohort_embds)
    print(f'Original embeds size: {len(org_embds)}')
    print(f'Cohort embeds size: {len(cohort_embds)}')
    print(f'Original embeds shape: {list(org_embds.values())[0].shape}')
    print(f'Cohort embeds shape: {list(cohort_embds.values())[0].shape}')

    if cfg["average_spk"]:
        print(f"Averaging cohort embeddings per speaker")
        spk_embds_dic = {}
        spk_embds_raw_dic = {}
        for k, v in cohort_embds.items():
            spk = utt2spk[k]
            if spk not in spk_embds_dic:
                spk_embds_dic[spk] = []
                spk_embds_raw_dic[spk] = []
            spk_embds_dic[spk].append(v)
            spk_embds_raw_dic[spk].append(cohort_embds_raw[k])
        cohort_embds = spk_embds_dic
        cohort_embds_raw = spk_embds_raw_dic

        new_cohort_embds = []
        new_cohort_embds_raw = []
        for spk in cohort_embds:
            new_cohort_embds.append(torch.stack(cohort_embds[spk], dim=0).mean(0))
            new_cohort_embds_raw.append(
                torch.stack(cohort_embds_raw[spk], dim=0).mean(0)
            )
    else:
        new_cohort_embds = []
        new_cohort_embds_raw = []
        for utt in cohort_embds:
            new_cohort_embds.append(cohort_embds[utt])
            new_cohort_embds_raw.append(cohort_embds_raw[utt])
    cohort_embds = torch.stack(new_cohort_embds, dim=0)
    cohort_embds_raw = torch.stack(new_cohort_embds_raw, dim=0)
    cohort_embds = to_device(cohort_embds, compute_device)
    cohort_embds_raw = to_device(cohort_embds_raw, compute_device)

    print(f"Cohort embeds size: {cohort_embds.size()}")
    if cohort_embds.size(0) < cfg["adaptive_cohort_size"]:
        print(
            f"Cohort size({cohort_embds.size(0)}) is smaller than"
            f" configured({cfg['adaptive_cohort_size']})."
            "Adjusting to cohort size"
        )
        cfg["adaptive_cohort_size"] = cohort_embds.size(0)
    if cfg["adaptive_cohort_size"] < 2:
        sys.exit(f"AS-Norm needs an adaptive cohort of at least 2 entries, got "
                 f"{cfg['adaptive_cohort_size']} (cohort size {cohort_embds.size(0)})")

    score_entries = []
    cohort_mean_entries = []
    for score in org_scores:
        utts, score, lab = score.strip().split(" ")
        enr_key, tst_key = utts.split("*")
        enr = to_device(org_embds[enr_key], compute_device)
        tst = to_device(org_embds[tst_key], compute_device)
        enr_raw = to_device(org_embds_raw[enr_key], compute_device)
        tst_raw = to_device(org_embds_raw[tst_key], compute_device)
        score = float(score)

        if enr.dim() == 1:
            enr = enr.unsqueeze(0)
        if tst.dim() == 1:
            tst = tst.unsqueeze(0)
        if enr_raw.dim() == 1:
            enr_raw = enr_raw.unsqueeze(0)
        if tst_raw.dim() == 1:
            tst_raw = tst_raw.unsqueeze(0)

        # e_c = -1.0 * torch.cdist(enr, cohort_embds).mean(0)
        # Cosine similarity with cohort: average across segments, pick top-k largest cos
        # enr: [E,D], cohort_embds: [C,D] (normalized)
        e_c = torch.mm(enr, cohort_embds.T).mean(0)  # [C]
        e_c_topk_vals, e_c_topk_idx = torch.topk(
            e_c, k=cfg["adaptive_cohort_size"]
        )

        e_c_m = torch.mean(e_c_topk_vals)
        e_c_s = torch.std(e_c_topk_vals)

        e_c_raw = torch.mm(enr_raw, cohort_embds_raw.T).mean(0)
        e_c_raw = e_c_raw.index_select(0, e_c_topk_idx)
        e_c_raw_m = torch.mean(e_c_raw)
        e_c_raw_s = torch.std(e_c_raw)

        # t_c = -1.0 * torch.cdist(tst, cohort_embds).mean(0)
        t_c = torch.mm(tst, cohort_embds.T).mean(0)  # [C]
        t_c_topk_vals, t_c_topk_idx = torch.topk(
            t_c, k=cfg["adaptive_cohort_size"]
        )

        t_c_m = torch.mean(t_c_topk_vals)
        t_c_s = torch.std(t_c_topk_vals)

        t_c_raw = torch.mm(tst_raw, cohort_embds_raw.T).mean(0)
        t_c_raw = t_c_raw.index_select(0, t_c_topk_idx)
        t_c_raw_m = torch.mean(t_c_raw)
        t_c_raw_s = torch.std(t_c_raw)

        for name, std in (("enrollment", e_c_s), ("test", t_c_s)):
            if not torch.isfinite(std) or std == 0:
                sys.exit(f"{utts}: cohort std of the {name} side is {std.item()}; "
                         "AS-Norm would divide by it")

        normscore_e = (score - e_c_m) / e_c_s
        normscore_t = (score - t_c_m) / t_c_s

        newscore = (normscore_e + normscore_t) / 2
        newscore = newscore.item()

        score_entries.append((utts, newscore, lab))
        cohort_mean_entries.append(
            (
                utts,
                e_c_m.item(),
                t_c_m.item(),
                e_c_s.item(),
                t_c_s.item(),
                e_c_raw_m.item(),
                t_c_raw_m.item(),
                e_c_raw_s.item(),
                t_c_raw_s.item(),
            )
        )

    cohort_mean_path = out_dir + ".cohort_mean"
    with open(cohort_mean_path, "w") as f:
        for (
            utts,
            e_c_m,
            t_c_m,
            e_c_s,
            t_c_s,
            e_c_raw_m,
            t_c_raw_m,
            e_c_raw_s,
            t_c_raw_s,
        ) in cohort_mean_entries:
            f.write(
                f"{utts} {e_c_m} {t_c_m} {e_c_s} {t_c_s} "
                f"{e_c_raw_m} {t_c_raw_m} {e_c_raw_s} {t_c_raw_s}\n"
            )

    with open(out_dir, "w") as f:
        for utts, newscore, lab in score_entries:
            f.write(f"{utts} {newscore} {lab}\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
