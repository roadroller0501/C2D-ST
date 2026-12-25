# Cohort list generation used for the C2D-ST paper results (in-house ESPnet 202402 tree).
# Unlike stock ESPnet it writes single utterances (cohort.scp, cohort_speech_shape)
# instead of utt1*utt2 pairs, and sorts the selected utterances by duration.
# Adapted from ESPnet egs2/TEMPLATE/spk1/pyscripts/utils/generate_cohort_list.py (Apache-2.0).
# Changed for the release: the unused variables trg_samp and samp_rate are removed (the
# sampling-rate argument is still accepted; output unchanged).
import sys

import numpy as np
import soundfile as sf
import yaml

np.random.seed(0)


def load_yaml(yamlfile):
    with open(yamlfile, "r") as stream:
        data = yaml.safe_load(stream)
        return data


def main(args):
    spk2utt = args[0]
    wav_scp = args[1]
    out_dir = args[2]
    cfg = load_yaml(args[3])
    print(cfg)
    with open(wav_scp) as f:
        lines = f.readlines()
    wav2dir_dic = {
        line.strip().split(" ")[0]: line.strip().split(" ")[1] for line in lines
    }

    with open(spk2utt, "r") as f:
        spk2utt = f.readlines()[: cfg["num_cohort_spk"]]

    utt_list = []
    # Map selected utterance id to its duration (seconds)
    utt2dur = {}
    # Map selected utterance id to its number of samples (shape)
    utt2shape = {}

    for spk in spk2utt:
        chunk = spk.strip().split(" ")
        spk = chunk[0]
        utts = sorted(chunk[1:])
        # Optional per-speaker selection order
        # cfg["per_spk_select_order"] in {"shuffle", "duration_desc", "duration_asc"}
        order = cfg.get("per_spk_select_order", "shuffle")
        durs = None
        if order == "shuffle":
            np.random.shuffle(utts)
        elif order in ("duration_desc", "duration_asc"):
            # Precompute durations for all utts of this speaker to sort once
            durs = {}
            for u in utts:
                info = sf.info(wav2dir_dic[u])
                durs[u] = info.duration
                utt2shape.setdefault(u, int(info.frames))
            utts = sorted(utts, key=lambda u: durs[u], reverse=(order == "duration_desc"))
        else:
            raise ValueError(
                f"Unknown per_spk_select_order='{order}'. "
                "Valid options are: 'shuffle', 'duration_desc', 'duration_asc'"
            )
        n_selected = 0
        for utt in utts:
            utt_file = wav2dir_dic[utt]
            # Reuse precomputed duration if available
            if isinstance(durs, dict):
                dur = durs[utt]
            else:
                info = sf.info(utt_file)
                dur = info.duration
                utt2shape.setdefault(utt, int(info.frames))
            if dur >= cfg["utt_select_sec"]:
                utt_list.append(utt)
                utt2dur[utt] = dur
                if utt not in utt2shape:
                    utt2shape[utt] = int(sf.info(utt_file).frames)
                n_selected += 1
                if n_selected == cfg["num_utt_per_spk"]:
                    break
    # Sort the selected utterances by duration in descending order
    utt_list = sorted(utt_list, key=lambda u: utt2dur[u], reverse=True)
    print(f"Cohort utterances selected, {len(utt_list)} utts, {len(spk2utt)} spks")

    # Write selected utts to cohort.scp (single-utterance list), keep wav.scp intact
    with open(out_dir + "/cohort.scp", "w") as f_coh:
        for utt in utt_list:
            f_coh.write(f"{utt} {wav2dir_dic[utt]}\n")

    # Keep compatibility files but avoid pairwise '*' keys
    # These files may be expected to exist by some parts of the pipeline
    open(out_dir + "/cohort2.scp", "w").close()
    with open(out_dir + "/cohort_speech_shape", "w") as f_shape:
        for utt in utt_list:
            f_shape.write(f"{utt} {utt2shape[utt]}\n")
    open(out_dir + "/cohort_label", "w").close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
