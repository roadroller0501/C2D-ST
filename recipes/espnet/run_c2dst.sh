#!/usr/bin/env bash
# C2D-ST on the stock ESPnet VoxCeleb recipe (ESPnet v.202612.post1, egs2/voxceleb/spk1).
#
# Once per environment / checkout:
#   pip install <C2D-ST> && python -m c2dst.install_pth   # registers C2D-ST in spk.sh's processes
#   mkdir -p egs2/voxceleb/spk1/conf/c2dst egs2/voxceleb/spk1/local/c2dst
#   cp -r <C2D-ST>/recipes/espnet/conf/.  egs2/voxceleb/spk1/conf/c2dst/
#   cp -r <C2D-ST>/recipes/espnet/local/. egs2/voxceleb/spk1/local/c2dst/
#   cp    <C2D-ST>/recipes/espnet/run_c2dst.sh  egs2/voxceleb/spk1/
# Then, in egs2/voxceleb/spk1, with the audio in VOXCELEB of db.sh as 16 kHz wav (VoxCeleb2
# converted from m4a; folder layout in local/c2dst/prepare_data.sh):
#   ./run_c2dst.sh --stage 1 --stop_stage 3 --ngpu 4
set -euo pipefail

stage=1
stop_stage=3
ngpu=4
conf=conf/c2dst
scripts=local/c2dst
test_sets=voxceleb1_test   # Vox1-O. Vox1-E/-H: after stage 1, run local/c2dst/make_vox1_eh.sh
                           # (data/voxceleb1_test_{e,h}), format them with
                           #   ./spk.sh --feats_type raw --skip_train true --stage 3 --stop_stage 3 \
                           #       --test_sets "voxceleb1_test_e voxceleb1_test_h"
                           # then pass --test_sets "voxceleb1_test voxceleb1_test_e voxceleb1_test_h"
exp_dir=exp/spk_c2dst_lmft_raw   # stage 3; pretrained model: exp/spk_c2dst_pretrain_raw_sp
                                 # (stage 3 needs dump/raw/voxceleb2_dev, which stage 2
                                 # formats; after stage 1 alone it prints the spk.sh command)
inference_model=latest.pth       # stage 3: file name in exp_dir (config.yaml is read there too)
reextract=false   # stage 3: true = extract all embeddings again, ignoring the .stamp files
paper_lists=      # stage 3: directory with the paper's lists without paths (cohort_speech_shape,
                  # qmf_train_speech_shape, qmf_train_label); empty = generate the lists

. utils/parse_options.sh

common=(--feats_type raw --ngpu "${ngpu}" --train_set voxceleb2_dev
        --valid_set voxceleb1_test --cohort_set voxceleb2_dev --test_sets "${test_sets}")

# 1. pretraining: data preparation (local/c2dst/prepare_data.sh, instead of spk.sh stage 1:
#    stock local/data.sh, then its MUSAN and RIR lists copied to data/), speed perturbation
#    (each speed a new speaker, 17,982 classes), stats, 20 epochs
#    -> exp/spk_c2dst_pretrain_raw_sp
if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    ${scripts}/prepare_data.sh
    ./spk.sh "${common[@]}" --stage 2 --stop_stage 5 \
        --speed_perturb_factors "0.9 1.0 1.1" --spk_config "${conf}/c2dst_pretrain.yaml"
fi

# 2. large-margin fine-tuning: no speed perturbation, 6 s crops, 2 epochs, initialised
#    from exp/spk_c2dst_pretrain_raw_sp/latest.pth (init_param in the conf)
#    -> exp/spk_c2dst_lmft_raw
if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    ./spk.sh "${common[@]}" --stage 3 --stop_stage 5 \
        --speed_perturb_factors "" --spk_config "${conf}/c2dst_lmft.yaml"
fi

# 3. scoring as in the paper, for ${exp_dir}/${inference_model}:
#    a. cohort list (10 utterances of each of the 5994 VoxCeleb2-dev speakers) and QMF
#       training trials, NumPy seed 0, in dump/raw/voxceleb2_dev/c2dst_lists.  Existing list
#       files are never overwritten: a complete set (e.g. lists copied from elsewhere) is
#       used as is and gets its marker (.cohort_done, .qmf_done); an incomplete set, an empty
#       list or a marker with an unknown value stops the run (move the directory away to
#       generate new lists).  The sets already there are both checked before anything is
#       written.  Then the cohort set is written first (or marked, if it had no marker) and the
#       QMF set after it.  A generator writes into a temporary directory and its files are moved
#       in when it has finished and no list is empty.  When the QMF generator fails, the run
#       stops and the cohort set stays; the next run uses it and generates only the QMF set.
#       These lists are not compared with the data: after changing VoxCeleb2 dev or the
#       cohort / QMF settings of decode_full.yaml, move the directory away and run again.
#       --paper_lists <dir>: instead of generating, rebuild the paper's lists from <dir>
#       (utterance ids, trials and labels, no paths) with the paths of
#       dump/raw/voxceleb2_dev/wav.scp (local/c2dst/paper_lists.py); it stops if an id is
#       not in that wav.scp.  A complete set already in c2dst_lists must equal the rebuilt
#       one, otherwise the run stops.  With --paper_lists, files and markers are written only
#       when both sets have passed.  The marker records the kind of the set (paper, generated,
#       adopted); a run without --paper_lists stops on a set made with it.
#    b. full-length embeddings of the test sets, the cohort and the QMF trials
#       (one forward pass per utterance).  An .npz is reused only if its .stamp (md5 of
#       the model file, config.yaml, decode_full.yaml, the utterance list and the c2dst
#       .py sources, and the neighborhood-attention path) matches; --reextract true
#       extracts again.  Do not run stage 3 twice at the same time on one exp_dir or on
#       one dump/raw/voxceleb2_dev/c2dst_lists: the runs would write the same files.
#    c. cosine scoring, AS-Norm (speaker-averaged cohort, top 500), QMF, EER / minDCF
#       (P_target 0.01) with the paper's scoring scripts in ${scripts}.  spk.sh stages 6-8 are
#       not used: the stock scripts compute AS-Norm, QMF and minDCF differently.
#    Results: ${exp_dir}/inference_c2dst/<test set>_metrics_{raw,scorenormed,qmf}
if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    [[ "${ngpu}" =~ ^(0|[1-9][0-9]*)$ ]] || {
        echo "$0: --ngpu '${ngpu}': give the number of GPUs as a decimal integer without leading" \
            "zeros (0 = CPU)" >&2
        exit 1; }
    case "${inference_model}" in
        */*) echo "$0: --inference_model ${inference_model}: give the name of a file in --exp_dir" \
            "(${exp_dir}), not a path. config.yaml is read from that directory, and weights of" \
            "another experiment can load into it without an error although they need their own" \
            "config.yaml; pass their directory as --exp_dir." >&2
            exit 1;;
    esac
    # the same for a link; a file that is missing is reported below
    if [ -f "${exp_dir}/${inference_model}" ] && [ -f "${exp_dir}/config.yaml" ]; then
        model_dir=$(dirname "$(realpath "${exp_dir}/${inference_model}")")
        config_dir=$(dirname "$(realpath "${exp_dir}/config.yaml")")
        if [ "${model_dir}" != "${config_dir}" ]; then
            echo "$0: ${exp_dir}/${inference_model} is a file of ${model_dir}, but" \
                "${exp_dir}/config.yaml is one of ${config_dir} (symbolic links resolved)." \
                "Weights of another experiment can load into this config without an error" \
                "although they need their own; pass the directory that holds both as --exp_dir." >&2
            exit 1
        fi
    fi
    . ./path.sh
    python=python3
    data=dump/raw
    infer=${exp_dir}/inference_c2dst
    lists=${data}/voxceleb2_dev/c2dst_lists
    utt2spk=${data}/voxceleb2_dev/utt2spk

    # formatted data: VoxCeleb2 dev without speed perturbation (cohort, QMF trials; stage 2
    # formats it, stage 1 only voxceleb2_dev_sp) and the test sets
    missing=()
    for f in spk2utt wav.scp utt2spk; do
        [ -s ${data}/voxceleb2_dev/${f} ] || missing+=("${data}/voxceleb2_dev/${f}")
    done
    if [ ${#missing[@]} -gt 0 ]; then
        echo "$0: missing ${missing[*]}. Format VoxCeleb2 dev without speed perturbation" \
            "(data/ comes from local/c2dst/prepare_data.sh):" >&2
        echo "  ./spk.sh --feats_type raw --train_set voxceleb2_dev --valid_set voxceleb1_test" \
            "--cohort_set voxceleb2_dev --test_sets \"${test_sets}\" --speed_perturb_factors \"\"" \
            "--stage 3 --stop_stage 3" >&2
        exit 1
    fi
    for t in ${test_sets}; do
        for f in wav.scp trial.scp trial2.scp trial_label; do
            [ -s ${data}/${t}/${f} ] || missing+=("${data}/${t}/${f}")
        done
    done
    if [ ${#missing[@]} -gt 0 ]; then
        echo "$0: missing ${missing[*]}. Format the test sets (data/<set> must exist;" \
            "Vox1-O: local/c2dst/prepare_data.sh, Vox1-E/-H: local/c2dst/make_vox1_eh.sh):" >&2
        echo "  ./spk.sh --feats_type raw --skip_train true --test_sets \"${test_sets}\"" \
            "--stage 3 --stop_stage 3" >&2
        exit 1
    fi
    if [ -n "${paper_lists}" ]; then
        for f in cohort_speech_shape qmf_train_speech_shape qmf_train_label; do
            [ -s "${paper_lists}/${f}" ] || {
                echo "$0: --paper_lists ${paper_lists}: ${f} missing or empty" >&2; exit 1; }
        done
    fi
    mkdir -p "${infer}/qmf" "${lists}"

    # The cohort and the QMF set.  The sets already in ${lists}, and with --paper_lists the
    # rebuilt ones, are checked before anything is written: a run that stops there leaves
    # ${lists} as it was.  Without --paper_lists the cohort set is then written or marked before
    # the QMF set is generated, and it stays when that fails; the next run goes on from it.
    want=generated
    [ -z "${paper_lists}" ] || want=paper
    lists_tmp=
    declare -A set_state set_kind
    list_files() {  # <cohort|qmf>: sets marker, files and nonempty (files that must hold lines)
        if [ "$1" = cohort ]; then
            marker=.cohort_done
            nonempty=(cohort.scp cohort_speech_shape)
            files=("${nonempty[@]}" cohort2.scp cohort_label)  # the last two are always empty
        else
            marker=.qmf_done
            nonempty=(qmf_train.scp qmf_train2.scp qmf_train_label qmf_train_wav.scp
                      qmf_train_speech_shape)
            files=("${nonempty[@]}")
        fi
    }
    stop_lists() {  # <message>: remove this run's temporary directory and stop
        [ -z "${lists_tmp}" ] || rm -rf "${lists_tmp}"
        echo "$0: $*" >&2
        exit 1
    }
    check_lists() {  # <cohort|qmf>: the set in ${lists}; sets set_state and set_kind, writes nothing
        local f kind='' present=() missing=()
        list_files "$1"
        # the marker holds the kind of the set: paper (--paper_lists), generated, or adopted
        # (a complete set found without marker and without --paper_lists)
        if [ -e "${lists}/${marker}" ]; then
            kind=$(cat "${lists}/${marker}")
            case "${kind}" in
                paper|generated|adopted) ;;
                *) stop_lists "${lists}/${marker} holds '${kind}' instead of paper, generated or" \
                    "adopted; nothing is overwritten. Remove that marker to use the $1 lists there" \
                    "as they are, or move ${lists} away to make new lists.";;
            esac
        fi
        for f in "${files[@]}"; do
            if [ -e "${lists}/${f}" ]; then present+=("${f}"); else missing+=("${f}"); fi
        done
        set_kind[$1]=${kind}
        set_state[$1]=absent
        [ ${#present[@]} -gt 0 ] || return 0
        [ ${#missing[@]} -eq 0 ] || stop_lists "incomplete $1 lists in ${lists}: missing" \
            "${missing[*]}. Nothing is overwritten; move that directory away to generate new lists."
        for f in "${nonempty[@]}"; do
            [ -s "${lists}/${f}" ] || stop_lists "${lists}/${f} is empty; not using or overwriting" \
                "${lists}. Move that directory away to generate new lists."
        done
        [ "${want}" = paper ] || [ "${kind}" != paper ] || stop_lists \
            "${lists} holds the paper's $1 lists (made with --paper_lists); nothing is overwritten." \
            "Pass --paper_lists again to use them, or move ${lists} away to generate new lists."
        set_state[$1]=complete
    }
    install_lists() {  # <cohort|qmf>: move the set from ${lists_tmp} to ${lists}
        local f
        list_files "$1"
        for f in "${nonempty[@]}"; do
            [ -s "${lists_tmp}/${f}" ] || stop_lists "the new ${f} is empty; the $1 lists were not" \
                "written to ${lists}. Check ${conf}/decode_full.yaml and ${data}/voxceleb2_dev."
        done
        # the marker first: when the moves are interrupted, the set is incomplete and the next
        # run stops; a complete set always has its kind
        echo "${want}" > "${lists}/${marker}"
        for f in "${files[@]}"; do mv -n "${lists_tmp}/${f}" "${lists}/${f}"; done
    }
    check_lists cohort
    check_lists qmf
    # a fresh directory; one left by an interrupted run is not touched (it may belong to
    # another run of this stage)
    if [ "${want}" = paper ]; then
        lists_tmp=$(mktemp -d "${lists}/.tmp_paper.XXXXXX")
        ${python} ${scripts}/paper_lists.py rebuild "${paper_lists}" ${data}/voxceleb2_dev/wav.scp \
            "${lists_tmp}" || stop_lists "--paper_lists ${paper_lists}: lists not rebuilt;" \
            "${lists} is unchanged"
        for gen in cohort qmf; do  # a set already there must be the paper's
            [ ${set_state[${gen}]} = complete ] || continue
            list_files ${gen}
            for f in "${files[@]}"; do
                cmp -s "${lists_tmp}/${f}" "${lists}/${f}" || stop_lists \
                    "${lists}/${f} differs from the list rebuilt from --paper_lists ${paper_lists};" \
                    "nothing is overwritten. Move ${lists} away to use the paper's lists."
            done
        done
        for gen in cohort qmf; do
            if [ ${set_state[${gen}]} = complete ]; then
                list_files ${gen}
                echo "Using the existing ${gen} lists in ${lists} (equal to the paper's)"
                echo paper > "${lists}/${marker}"
            else
                install_lists ${gen}
            fi
        done
        rm -rf "${lists_tmp}"
    else
        for gen in cohort qmf; do
            if [ ${set_state[${gen}]} = complete ]; then
                [ -z "${set_kind[${gen}]}" ] || continue
                list_files ${gen}
                echo "Using the existing ${gen} lists in ${lists} (no ${marker} marker; writing it)"
                echo adopted > "${lists}/${marker}"
                continue
            fi
            lists_tmp=$(mktemp -d "${lists}/.tmp_${gen}.XXXXXX")
            if [ ${gen} = cohort ]; then
                ${python} ${scripts}/generate_cohort_list.py ${data}/voxceleb2_dev/spk2utt \
                    ${data}/voxceleb2_dev/wav.scp "${lists_tmp}" "${conf}/decode_full.yaml" 16k
            else  # reads the cohort set above
                ${python} ${scripts}/generate_qmf_train_list.py ${data}/voxceleb2_dev/spk2utt \
                    ${data}/voxceleb2_dev/wav.scp "${lists_tmp}" "${conf}/decode_full.yaml" \
                    ${utt2spk} ${lists}/cohort_label 16k
            fi || stop_lists "the ${gen} lists were not generated"
            install_lists ${gen}
            rmdir "${lists_tmp}"
        done
    fi
    lists_tmp=

    # One single-GPU extraction process per GPU, each on every ngpu-th utterance, then
    # merged.
    case "${reextract}" in true|false) ;; *) echo "$0: --reextract true|false" >&2; exit 1;; esac
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES}"
        if [ ${#gpus[@]} -lt ${ngpu} ]; then
            echo "$0: --ngpu ${ngpu} but CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} lists" \
                "${#gpus[@]} GPU(s)" >&2
            exit 1
        fi
    else
        if [ ${ngpu} -gt 0 ]; then
            ngpu_seen=$(${python} -c "import torch; print(torch.cuda.device_count())")
            if [ ${ngpu} -gt ${ngpu_seen} ]; then
                echo "$0: --ngpu ${ngpu} but PyTorch sees ${ngpu_seen} GPU(s); pass" \
                    "--ngpu ${ngpu_seen} (or set CUDA_VISIBLE_DEVICES)" >&2
                exit 1
            fi
        fi
        read -ra gpus <<< "$(seq -s ' ' 0 $((ngpu - 1)))"
    fi
    nshard=$(( ngpu > 0 ? ngpu : 1 ))
    for f in "${exp_dir}/${inference_model}" "${exp_dir}/config.yaml"; do
        [ -f "${f}" ] || { echo "$0: ${f} not found" >&2; exit 1; }
    done
    md5() { md5sum < "$1" | cut -d' ' -f1; }
    # the model file must load strictly into the model of config.yaml: ESPnet's extractor
    # loads non-strictly and would embed with initial weights otherwise
    ${python} -c 'import sys
from c2dst.model import C2DST
try:
    C2DST.from_pretrained(sys.argv[1], sys.argv[2])
except Exception as e:
    sys.exit(f"{sys.argv[1]} does not load into the model of {sys.argv[2]}: "
             f"{type(e).__name__}: {str(e)[:500]}")' "${exp_dir}/${inference_model}" \
        "${exp_dir}/config.yaml" || { echo "$0: stopped before extraction" >&2; exit 1; }
    # neighborhood-attention path of the extraction (embeddings differ by ~1e-5 between them),
    # decided by c2dst.nn.attention.model_na_path for the model of config.yaml on every GPU
    # of the run; they must agree
    if [ ${ngpu} -eq 0 ]; then
        na_path=cpu
    else
        run_gpus=$(IFS=,; echo "${gpus[*]:0:${nshard}}")
        na_path=$(CUDA_VISIBLE_DEVICES=${run_gpus} ${python} -c 'import sys, torch
if not torch.cuda.is_available():
    print("cuda-unavailable")  # extraction with --ngpu > 0 will fail
    raise SystemExit
from c2dst.model import C2DST
from c2dst.nn.attention import model_na_path  # the decision of the model itself
model = C2DST.from_config(sys.argv[1])
paths = [model_na_path(model, f"cuda:{i}") for i in range(torch.cuda.device_count())]
if len(set(paths)) > 1:
    names = [torch.cuda.get_device_name(i) for i in range(len(paths))]
    sys.exit("GPUs of this run take different attention paths: "
             + ", ".join(f"{n}: {p}" for n, p in zip(names, paths))
             + "; use GPUs of one kind (CUDA_VISIBLE_DEVICES) or C2DST_NA_TRITON=0")
print(paths[0])' "${exp_dir}/config.yaml") || { echo "$0: ${na_path:-attention-path check failed}" >&2; exit 1; }
    fi
    stamp_base="model $(md5 "${exp_dir}/${inference_model}") config $(md5 "${exp_dir}/config.yaml")"
    stamp_base+=" decode $(md5 "${conf}/decode_full.yaml") na ${na_path}"
    # the c2dst code that extraction imports (a code update extracts again)
    c2dst_dir=$(${python} -c "import c2dst, os; print(os.path.dirname(c2dst.__file__))")
    stamp_base+=" code $(cd "${c2dst_dir}" && find . -name '*.py' | LC_ALL=C sort | xargs md5sum | md5sum | cut -d' ' -f1)"
    # Shards run in the background, where a non-interactive bash makes them ignore SIGINT:
    # when this script is interrupted, terminated or ends early, it stops them with SIGTERM.
    stop_shards() {
        local p running
        trap '' INT TERM HUP
        running=$(jobs -pr)  # only children that still run, never a reused PID
        for p in ${running}; do kill -TERM "${p}" 2> /dev/null || true; done
        for p in ${running}; do wait "${p}" 2> /dev/null || true; done
    }
    extract() {  # <utterance list (id path)> <output .npz>
        local dir stamp=${2%.npz}.stamp k pids=() shards=() want n nlines
        want="${stamp_base} list $(md5 "$1")"
        if ! ${reextract} && [ -f "$2" ] && [ -f "${stamp}" ] && [ "$(cat "${stamp}")" = "${want}" ]; then
            echo "Reusing $2 (same model, configs, code, list and attention path)"
            return 0
        fi
        rm -f "${stamp}" "$2"
        # this run's shards only; directories of earlier runs (their logs) are left alone
        dir=$(mktemp -d "${2%.npz}.shards.XXXXXX")
        nlines=$(grep -c . "$1" || true)
        [ "${nlines}" -gt 0 ] || { echo "$0: $1 lists no utterances" >&2; exit 1; }
        n=$(( nlines < nshard ? nlines : nshard ))  # no empty shards
        echo "Extracting ${nlines} embeddings -> $2, logs: ${dir}/*/extract.log"
        trap 'stop_shards; trap - EXIT; exit 130' INT
        trap 'stop_shards; trap - EXIT; exit 143' TERM
        trap 'stop_shards; trap - EXIT; exit 129' HUP
        trap 'rc=$?; stop_shards; exit "${rc}"' EXIT
        for k in $(seq 0 $((n - 1))); do
            mkdir -p "${dir}/${k}/list"
            awk -v k=${k} -v n=${n} 'NF && (++i - 1) % n == k' "$1" > "${dir}/${k}/list/wav.scp"
            CUDA_VISIBLE_DEVICES=${gpus[k]:-} ${python} -m c2dst.espnet.spk_embed_extract \
                --ngpu $(( ngpu > 0 ? 1 : 0 )) --use_preprocessor true \
                --output_dir "${dir}/${k}" --config "${conf}/decode_full.yaml" \
                --data_path_and_name_and_type "${dir}/${k}/list/wav.scp,speech,sound" \
                --shape_file "${dir}/${k}/list/wav.scp" --valid_batch_type unsorted \
                --fold_length 120000 --spk_train_config "${exp_dir}/config.yaml" \
                --spk_model_file "${exp_dir}/${inference_model}" \
                > "${dir}/${k}/extract.log" 2>&1 &
            pids+=($!)
            shards+=("${dir}/${k}/list_embeddings.npz")
        done
        # wait in completion order: the first failure stops the other shards at once (EXIT trap)
        local running=("${!pids[@]}") still
        while [ ${#running[@]} -gt 0 ]; do
            still=()
            for k in "${running[@]}"; do
                if kill -0 "${pids[k]}" 2> /dev/null; then still+=("${k}"); continue; fi
                if ! wait "${pids[k]}"; then
                    echo "$0: extraction failed, see ${dir}/${k}/extract.log" >&2
                    exit 1
                fi
            done
            running=(${still[@]+"${still[@]}"})  # bash < 4.4: "${still[@]}" of an empty array
                                                 # is an error with set -u
            [ ${#running[@]} -eq 0 ] || sleep 1
        done
        trap - INT TERM HUP EXIT  # every shard has been waited for
        # merge this run's shards; the keys must be exactly the utterance ids of the list
        ${python} -c 'import sys, numpy as np
lst, out, shards = sys.argv[1], sys.argv[2], sys.argv[3:]
ids = [line.split(maxsplit=1)[0] for line in open(lst) if line.strip()]
if len(set(ids)) != len(ids):
    sys.exit(f"{lst}: duplicate utterance ids")
embd = {}
for f in shards:
    embd.update(np.load(f))
missing, extra = set(ids) - set(embd), set(embd) - set(ids)
if missing or extra:
    sys.exit(f"{out}: {len(missing)} ids of {lst} without embedding (e.g. {sorted(missing)[:3]}), "
             f"{len(extra)} not in the list (e.g. {sorted(extra)[:3]})")
np.savez(out[:-len(".npz")] + ".tmp.npz", **embd)' "$1" "$2" "${shards[@]}"
        mv "${2%.npz}.tmp.npz" "$2"
        rm -f "${shards[@]}"  # merged; the shard logs stay in ${dir}
        echo "${want}" > "${stamp}"
    }
    mkdir -p "${infer}/test"
    # union of the test sets; one utterance id must not name two different files
    for t in ${test_sets}; do cat ${data}/${t}/wav.scp; done | sort -u > "${infer}/test/wav.scp"
    dup=$(cut -d' ' -f1 "${infer}/test/wav.scp" | LC_ALL=C sort | uniq -d | awk 'NR <= 3')
    if [ -n "${dup}" ]; then
        echo "$0: utterance ids with different paths in the wav.scp of ${test_sets}:" \
            ${dup} >&2
        exit 1
    fi
    extract "${infer}/test/wav.scp" "${infer}/test_embeddings.npz"
    extract ${lists}/cohort.scp "${infer}/cohort_embeddings.npz"
    extract ${lists}/qmf_train_wav.scp "${infer}/qmf/qmf_train_embeddings.npz"

    # QMF training trials: cosine, then AS-Norm (also writes .cohort_mean)
    ${python} ${scripts}/spk_calculate_scores_from_embeddings.py \
        "${infer}/qmf/qmf_train_embeddings.npz" ${lists}/qmf_train_label \
        "${infer}/qmf/qmf_train_raw_trial_scores"
    ${python} ${scripts}/spk_apply_score_norm.py "${infer}/qmf/qmf_train_raw_trial_scores" \
        "${infer}/qmf/qmf_train_embeddings.npz" "${infer}/cohort_embeddings.npz" ${utt2spk} \
        "${infer}/qmf/qmf_train_scorenormed_scores" "${conf}/decode_full.yaml" 0
    for t in ${test_sets}; do
        ${python} ${scripts}/spk_calculate_scores_from_embeddings.py "${infer}/test_embeddings.npz" \
            ${data}/${t}/trial_label "${infer}/${t}_raw_trial_scores"
        ${python} ${scripts}/spk_apply_score_norm.py "${infer}/${t}_raw_trial_scores" \
            "${infer}/test_embeddings.npz" "${infer}/cohort_embeddings.npz" ${utt2spk} \
            "${infer}/${t}_scorenormed_scores" "${conf}/decode_full.yaml" 0
        ${python} ${scripts}/spk_apply_qmf_func.py ${lists}/qmf_train.scp ${lists}/qmf_train2.scp \
            "${infer}/qmf/qmf_train_scorenormed_scores" "${infer}/qmf/qmf_train_embeddings.npz" \
            ${data}/${t}/trial.scp ${data}/${t}/trial2.scp "${infer}/${t}_scorenormed_scores" \
            "${infer}/test_embeddings.npz" "${infer}/qmf/${t}_qmf_scores"
        for m in raw:${t}_raw_trial_scores scorenormed:${t}_scorenormed_scores qmf:qmf/${t}_qmf_scores; do
            ${python} ${scripts}/calculate_eer_mindcf.py "${infer}/${m#*:}" "${infer}/${t}_metrics_${m%%:*}"
            echo "${t} ${m%%:*}: $(tail -1 "${infer}/${t}_metrics_${m%%:*}")"
        done
    done
fi
