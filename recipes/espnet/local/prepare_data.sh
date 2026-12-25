#!/usr/bin/env bash
# Data preparation of egs2/voxceleb/spk1 for C2D-ST (added for the C2D-ST release; not an
# ESPnet script): the stock local/data.sh on the audio in ${VOXCELEB} of db.sh, then its MUSAN
# and RIR lists copied to data/, where spk.sh stage 3 reads them (data.sh writes them to
# ${VOXCELEB}).
#
# Audio that must be in ${VOXCELEB} first:
#   voxceleb1/dev/<speaker>/<video>/<utterance>.wav
#   voxceleb1/test/<speaker>/<video>/<utterance>.wav
#   voxceleb2/dev/<speaker>/<video>/<utterance>.wav     (converted from m4a)
# The stock local/data_prep.py lists only *.wav files.  Folders between voxceleb1/dev and
# <speaker> are allowed; symbolic links below voxceleb1/dev are not followed.
# Downloaded into ${VOXCELEB} when missing: veri_test2.txt (Vox1-O trials), rirs_noises.zip and
# musan.tar.gz (extracted to RIRS_NOISES/ and musan/).
#
# data.sh uses an existing musan/ or RIRS_NOISES/ as it is, also when an earlier extraction was
# interrupted.  So the trials and the four lists are counted, and nothing is copied to data/
# when a number differs.  Nothing in ${VOXCELEB} is removed by this script.
#
# local/data.sh runs from its stage 3.  Stages 1 and 2 download the VoxCeleb txt files and
# crawl the audio; with the audio present they are not needed, and a second run of stage 1
# fails (mv onto the txt folder of the first run).  This script can run again; data.sh then
# appends the same lines to data/voxceleb12_devs, which C2D-ST does not use.
#
# usage (in egs2/voxceleb/spk1): local/c2dst/prepare_data.sh [--num_trials_o <n>]
#            [--num_musan_music <n>] [--num_musan_noise <n>] [--num_musan_speech <n>]
#            [--num_rirs <n>]
#   --num_trials_o: trials veri_test2.txt must have (default: the official cleaned list, 37611)
#   --num_musan_*, --num_rirs: files each list must have (default: all wav files of
#                musan/{music,noise,speech} in musan.tar.gz, 660, 930 and 426, and of
#                simulated_rirs/{mediumroom,smallroom} in rirs_noises.zip, 2 x 20000)
set -euo pipefail

num_trials_o=37611
num_musan_music=660
num_musan_noise=930
num_musan_speech=426
num_rirs=40000
. utils/parse_options.sh
[ $# -eq 0 ] || { echo "$0: unexpected argument $1 (options only; set VOXCELEB in db.sh)" >&2; exit 2; }
. ./db.sh
[ -n "${VOXCELEB:-}" ] || { echo "$0: VOXCELEB is not set in db.sh" >&2; exit 1; }

for d in voxceleb1/dev voxceleb1/test voxceleb2/dev; do
    wav=
    [ ! -d "${VOXCELEB}/${d}" ] || \
        wav=$(find "${VOXCELEB}/${d}/" -mindepth 3 -name '*.wav' -print -quit)
    if [ -z "${wav}" ]; then
        echo "$0: no .wav file in ${VOXCELEB}/${d}. Expected" \
            "${VOXCELEB}/${d}/<speaker>/<video>/<utterance>.wav (VOXCELEB is set in db.sh;" \
            "VoxCeleb2 has to be converted from m4a to 16 kHz wav; other formats are not" \
            "listed)" >&2
        exit 1
    fi
done

check_trials() {  # <veri_test2.txt>
    local n
    n=$(grep -c . "$1" || true)
    [ "${n}" -eq "${num_trials_o}" ] || {
        echo "$0: $1 has ${n} trials, expected ${num_trials_o} (an incomplete download?). Remove" \
            "the file to download it again, or pass --num_trials_o for another list" >&2
        exit 1; }
}
if [ ! -s "${VOXCELEB}/veri_test2.txt" ]; then
    wget -O "${VOXCELEB}/veri_test2.txt.tmp" \
        https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test2.txt
    check_trials "${VOXCELEB}/veri_test2.txt.tmp"
    mv "${VOXCELEB}/veri_test2.txt.tmp" "${VOXCELEB}/veri_test2.txt"
fi
check_trials "${VOXCELEB}/veri_test2.txt"

local/data.sh --data_dir_prefix "${VOXCELEB}" --stage 3

lists=(musan_music.scp musan_noise.scp musan_speech.scp rirs.scp)
for f in "${lists[@]}"; do
    [ -s "${VOXCELEB}/${f}" ] || {
        echo "$0: ${VOXCELEB}/${f} is missing or empty after local/data.sh; check" \
            "${VOXCELEB}/musan and ${VOXCELEB}/RIRS_NOISES" >&2; exit 1; }
done
check_files() {  # <list> <number of files> <option> <folder> <archive>
    local n
    n=$(grep -c . "${VOXCELEB}/$1" || true)
    [ "${n}" -eq "$2" ] || {
        echo "$0: ${VOXCELEB}/$1 has ${n} files, expected $2; nothing copied to data/. Check" \
            "${VOXCELEB}/$4: if its extraction was incomplete, remove that folder (and" \
            "${VOXCELEB}/$5 if its download was) and run this again; it is then extracted" \
            "(downloaded) again. Pass --$3 for another set of files" >&2
        exit 1; }
}
check_files musan_music.scp "${num_musan_music}" num_musan_music musan musan.tar.gz
check_files musan_noise.scp "${num_musan_noise}" num_musan_noise musan musan.tar.gz
check_files musan_speech.scp "${num_musan_speech}" num_musan_speech musan musan.tar.gz
check_files rirs.scp "${num_rirs}" num_rirs RIRS_NOISES rirs_noises.zip

# data/<list> can be a symbolic link (to the list in ${VOXCELEB} or elsewhere): the link itself is
# replaced, not the file it points to
tmp=$(mktemp -d data/.lists.XXXXXX)
trap 'rm -rf "${tmp}"' EXIT
for f in "${lists[@]}"; do cp "${VOXCELEB}/${f}" "${tmp}/${f}"; done
for f in "${lists[@]}"; do mv -fT "${tmp}/${f}" "data/${f}"; done
echo "$0: data/ prepared from ${VOXCELEB}"
