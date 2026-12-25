#!/usr/bin/env bash
# Vox1-E / Vox1-H data directories for egs2/voxceleb/spk1, built as in the in-house tree
# that produced the paper's numbers (added for the C2D-ST release; not an ESPnet script):
#   data/voxceleb1_test_{e,h}/trial*.scp, trial_label = local/convert_trial.py on the cleaned
#                     lists list_test_all2.txt / list_test_hard2.txt, with the wav.scp of
#                     voxceleb1_dev + voxceleb1_test (both made by stock local/data.sh stage 4)
#   data/voxceleb1_test_{e,h}/wav.scp, utt2spk = those of voxceleb1_dev + voxceleb1_test,
#                     restricted to the utterances of the set's trials (the in-house sets kept
#                     all of them; ids and paths are the same, only fewer to extract)
#   data/voxceleb1_test_{e,h}/spk2utt = from utt2spk
# Then format them into dump/raw like the other test sets:
#   ./spk.sh --feats_type raw --skip_train true \
#       --test_sets "voxceleb1_test_e voxceleb1_test_h" --stage 3 --stop_stage 3
#
# usage (in egs2/voxceleb/spk1): local/c2dst/make_vox1_eh.sh [--lists_dir <dir>]
#                                    [--num_trials_e <n>] [--num_trials_h <n>]
#   --lists_dir: directory with list_test_all2.txt and list_test_hard2.txt; missing lists are
#                downloaded there (default: ${VOXCELEB} from db.sh)
#   --num_trials_e, --num_trials_h: trials each list must have (default: the official cleaned
#                lists, 579818 and 550894); with another number nothing is written to data/
set -euo pipefail
export LC_ALL=C

lists_dir=
num_trials_e=579818
num_trials_h=550894
. utils/parse_options.sh
if [ -z "${lists_dir}" ]; then
    . ./db.sh
    lists_dir=${VOXCELEB}
fi

for d in data/voxceleb1_dev data/voxceleb1_test; do
    for f in wav.scp utt2spk; do
        [ -s "${d}/${f}" ] || { echo "$0: ${d}/${f} missing; run local/c2dst/prepare_data.sh (run_c2dst.sh stage 1) first" >&2; exit 1; }
    done
done

check_trials() {  # <list file> <expected number of trials>
    local n
    n=$(grep -c . "$1" || true)
    [ "${n}" -eq "$2" ] || {
        echo "$0: $1 has ${n} trials, expected $2 (an incomplete download?). Remove the file to" \
            "download it again, or pass --num_trials_e / --num_trials_h for another list" >&2
        exit 1; }
}
mkdir -p "${lists_dir}"
for x in "list_test_all2.txt ${num_trials_e}" "list_test_hard2.txt ${num_trials_h}"; do
    list=${lists_dir}/${x% *}
    if [ ! -s "${list}" ]; then  # under another name until it is complete
        wget -O "${list}.tmp" "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/${x% *}"
        check_trials "${list}.tmp" "${x#* }"
        mv "${list}.tmp" "${list}"
    fi
    check_trials "${list}" "${x#* }"
done

for x in e:list_test_all2.txt h:list_test_hard2.txt; do
    d=data/voxceleb1_test_${x%%:*}
    mkdir -p "${d}"
    for f in wav.scp utt2spk; do
        cat data/voxceleb1_dev/${f} data/voxceleb1_test/${f} | sort -u > "${d}/${f}.all"
    done
    dup=$(cut -d' ' -f1 "${d}/wav.scp.all" | uniq -d | awk 'NR <= 3')
    [ -z "${dup}" ] || { echo "$0: utterance ids in both dev and test: ${dup}" >&2; exit 1; }
    python3 local/convert_trial.py --trial "${lists_dir}/${x#*:}" --scp "${d}/wav.scp.all" --out "${d}"
    # keep the utterances the trials use
    tr '*' ' ' < "${d}/trial_label" | awk '{print $1; print $2}' | sort -u > "${d}/trial_utts"
    for f in wav.scp utt2spk; do
        awk 'NR == FNR {keep[$1]; next} $1 in keep' "${d}/trial_utts" "${d}/${f}.all" > "${d}/${f}"
        rm "${d}/${f}.all"
    done
    rm "${d}/trial_utts"
    utils/utt2spk_to_spk2utt.pl "${d}/utt2spk" > "${d}/spk2utt"
    echo "${d}: $(wc -l < "${d}/wav.scp") utterances, $(wc -l < "${d}/trial_label") trials"
done
