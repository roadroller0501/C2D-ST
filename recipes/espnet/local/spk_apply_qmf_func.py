# QMF used for the C2D-ST paper results (in-house ESPnet 202402 tree).
# Unlike stock ESPnet the features are the score, log max/min duration (clipped to 2-40 s)
# and L1/L2 norm max/min of the embeddings (no per-dimension standard deviations).
# Adapted from ESPnet egs2/TEMPLATE/spk1/pyscripts/utils/spk_apply_qmf_func.py (Apache-2.0).
import os
import sys

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression


def generate_data(utt2dur, scores, embed_dic, cohort_stats=None):
    data = []
    labels = []
    for line in scores:
        utts, score, lab = line.strip().split(" ")
        utt1, utt2 = utts.split("*")
        data_cur = []

        # add score
        data_cur.append(float(score))
        labels.append(int(lab))

        # add durations
        max_dur = 40
        min_dur = 2
        dur1 = np.clip(sf.info(utt2dur[utt1]).duration, min_dur, max_dur)
        dur2 = np.clip(sf.info(utt2dur[utt2]).duration, min_dur, max_dur)
        dur_max = np.max([dur1, dur2])
        dur_min = np.min([dur1, dur2])
        dur_log_max = np.log(dur_max)
        dur_log_min = np.log(dur_min)
        dur_ratio = dur_max / dur_min
        # data_cur.append(dur_max)
        # data_cur.append(dur_min)
        data_cur.append(dur_log_max)
        data_cur.append(dur_log_min)
        # data_cur.append(dur_ratio)

        # add embedding norms
        embed1 = embed_dic[utt1]
        embed2 = embed_dic[utt2]
        if embed1.ndim == 1:
            embed1 = embed1.reshape(1, -1)
        if embed2.ndim == 1:
            embed2 = embed2.reshape(1, -1)
        # l1norms1 = np.mean(np.linalg.norm(embed1, ord=1, axis=1))
        # l1norms2 = np.mean(np.linalg.norm(embed2, ord=1, axis=1))
        # l2norms1 = np.mean(np.linalg.norm(embed1, ord=2, axis=1))
        # l2norms2 = np.mean(np.linalg.norm(embed2, ord=2, axis=1))
        l1norms1 = np.linalg.norm(np.mean(embed1, axis=0), ord=1)
        l1norms2 = np.linalg.norm(np.mean(embed2, axis=0), ord=1)
        l2norms1 = np.linalg.norm(np.mean(embed1, axis=0), ord=2)
        l2norms2 = np.linalg.norm(np.mean(embed2, axis=0), ord=2)
        l1norms_max = np.max([l1norms1, l1norms2])
        l1norms_min = np.min([l1norms1, l1norms2])
        l2norms_max = np.max([l2norms1, l2norms2])
        l2norms_min = np.min([l2norms1, l2norms2])
        data_cur.append(l1norms_max)
        data_cur.append(l1norms_min)
        data_cur.append(l2norms_max)
        data_cur.append(l2norms_min)

        # add std as proposed in The ID R&D VoxCeleb Speaker Recognition
        # Challenge 2023 System Description
        stdmean1 = np.std(np.mean(embed1, axis=0))
        stdmean2 = np.std(np.mean(embed2, axis=0))
        # meanstd1 = np.mean(np.std(embed1, axis=0))
        # meanstd2 = np.mean(np.std(embed2, axis=0))
        # stdstd1 = np.std(np.std(embed1, axis=0))
        # stdstd2 = np.std(np.std(embed2, axis=0))
        meanstd1 = np.mean(np.std(embed1, axis=1))
        meanstd2 = np.mean(np.std(embed2, axis=1))
        stdstd1 = np.std(np.std(embed1, axis=1))
        stdstd2 = np.std(np.std(embed2, axis=1))
        stdmean_max = np.max([stdmean1, stdmean2])
        stdmean_min = np.min([stdmean1, stdmean2])
        meanstd_max = np.max([meanstd1, meanstd2])
        meanstd_min = np.min([meanstd1, meanstd2])
        stdstd_max = np.max([stdstd1, stdstd2])
        stdstd_min = np.min([stdstd1, stdstd2])
        # data_cur.append(stdmean_max)
        # data_cur.append(stdmean_min)
        # data_cur.append(meanstd_max)
        # data_cur.append(meanstd_min)
        # data_cur.append(stdstd_max)
        # data_cur.append(stdstd_min)

        if cohort_stats is not None:
            if utts in cohort_stats:
                (
                    e_c_m,
                    t_c_m,
                    e_c_s,
                    t_c_s,
                    e_c_ip_m,
                    t_c_ip_m,
                    e_c_ip_s,
                    t_c_ip_s,
                ) = cohort_stats[utts]
            else:
                (
                    e_c_m,
                    t_c_m,
                    e_c_s,
                    t_c_s,
                    e_c_ip_m,
                    t_c_ip_m,
                    e_c_ip_s,
                    t_c_ip_s,
                ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            cohortmean_max = np.max([e_c_m, t_c_m])
            cohortmean_min = np.min([e_c_m, t_c_m])
            cohortstd_max = np.max([e_c_s, t_c_s])
            cohortstd_min = np.min([e_c_s, t_c_s])
            # data_cur.append(cohortmean_max)
            # data_cur.append(cohortmean_min)
            # data_cur.append(cohortstd_max)
            # data_cur.append(cohortstd_min)
            # data_cur.append(e_c_m)
            # data_cur.append(t_c_m)
            # data_cur.append(e_c_s)
            # data_cur.append(t_c_s)
            ipmean_max = np.max([e_c_ip_m, t_c_ip_m])
            ipmean_min = np.min([e_c_ip_m, t_c_ip_m])
            ipstd_max = np.max([e_c_ip_s, t_c_ip_s])
            ipstd_min = np.min([e_c_ip_s, t_c_ip_s])
            # data_cur.append(ipmean_max)
            # data_cur.append(ipmean_min)
            # data_cur.append(ipstd_max)
            # data_cur.append(ipstd_min)
            # data_cur.append(e_c_ip_m)
            # data_cur.append(t_c_ip_m)
            # data_cur.append(e_c_ip_s)
            # data_cur.append(t_c_ip_s)

        # data_cur.append(1)

        data.append(data_cur)
    data = np.array(data, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    print(f"data shape: {data.shape}")
    print(f"labels shape: {labels.shape}")
    return data, labels


def load_values(trial, trial2, scores, embed_dic):
    utt2dir = {}
    with open(trial) as f:
        lines = f.readlines()
    tmp_dic = {
        line.strip().split(" ")[0].split("*")[0]: line.strip().split(" ")[1]
        for line in lines
    }
    utt2dir.update(tmp_dic)
    with open(trial2) as f:
        lines = f.readlines()
    tmp_dic = {
        line.strip().split(" ")[0].split("*")[1]: line.strip().split(" ")[1]
        for line in lines
    }
    utt2dir.update(tmp_dic)

    with open(scores) as f:
        scores = f.readlines()

    embed_dic = dict(np.load(embed_dic))

    return utt2dir, scores, embed_dic


def load_cohort_stats(scores_path: str):
    cohort_mean_path = scores_path + ".cohort_mean"
    if not os.path.exists(cohort_mean_path):
        return None
    cohort_stats = {}
    with open(cohort_mean_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utts = parts[0]
            try:
                e_c_m = float(parts[1])
                t_c_m = float(parts[2])
                e_c_s = float(parts[3])
                t_c_s = float(parts[4])
            except ValueError:
                continue
            e_c_ip_m = 0.0
            t_c_ip_m = 0.0
            e_c_ip_s = 0.0
            t_c_ip_s = 0.0
            if len(parts) >= 9:
                try:
                    e_c_ip_m = float(parts[5])
                    t_c_ip_m = float(parts[6])
                    e_c_ip_s = float(parts[7])
                    t_c_ip_s = float(parts[8])
                except ValueError:
                    continue
            cohort_stats[utts] = (
                e_c_m,
                t_c_m,
                e_c_s,
                t_c_s,
                e_c_ip_m,
                t_c_ip_m,
                e_c_ip_s,
                t_c_ip_s,
            )
    return cohort_stats


def main(args):
    qmf_train_trial = args[0]
    qmf_train_trial2 = args[1]
    qmf_train_scores = args[2]
    qmf_train_embed_dic = args[3]

    test_trial = args[4]
    test_trial2 = args[5]
    test_scores = args[6]
    test_embed_dic = args[7]

    out_dir = args[8]

    qmf_train_scores_path = qmf_train_scores
    test_scores_path = test_scores

    qmf_utt2dir, qmf_train_scores, qmf_train_embed_dic = load_values(
        qmf_train_trial,
        qmf_train_trial2,
        qmf_train_scores,
        qmf_train_embed_dic,
    )
    qmf_cohort_stats = load_cohort_stats(qmf_train_scores_path)
    train_data, train_labels = generate_data(
        qmf_utt2dir,
        qmf_train_scores,
        qmf_train_embed_dic,
        qmf_cohort_stats,
    )

    test_utt2dir, test_scores, test_embed_dic = load_values(
        test_trial,
        test_trial2,
        test_scores,
        test_embed_dic,
    )
    test_cohort_stats = load_cohort_stats(test_scores_path)
    test_data, test_labels = generate_data(
        test_utt2dir,
        test_scores,
        test_embed_dic,
        test_cohort_stats,
    )

    # solver can be also newton-cholesky, lbfgs, and more.
    # check https://scikit-learn.org/stable/modules/generated/
    # sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.
    # LogisticRegression.decision_function
    lr = LogisticRegression(random_state=0, solver="lbfgs", max_iter=1000)
    print("Logistic regression fitting started")
    lr.fit(train_data, train_labels)

    print("generate QMF scores")
    test_scores = lr.predict_proba(test_data)
    print(test_scores[:10], test_labels[:10])
    print(test_scores.shape)
    test_scores = test_scores[:, 1]

    with open(args[6]) as f:
        test_lines = f.readlines()
    test_lines = [line.strip().split(" ")[0] for line in test_lines]
    with open(out_dir, "w", buffering=100) as f:
        for line, s, l in zip(test_lines, test_scores, test_labels):
            f.write(f"{line} {s} {l}\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
