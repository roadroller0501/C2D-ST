# Code

Model code, weights and ESPnet training recipes of C2D-ST for the latest ESPnet
(v.202612.post1), inference and training with the latest WeSpeaker (master, September 2026),
a plain PyTorch entry point for inference and an export to ONNX. Paths are relative to the
repository root.

| Path | Content |
|---|---|
| `c2dst/` | model (`c2dst/nn/`), plain PyTorch loading and inference (`model.py`, `infer.py`) |
| `c2dst/espnet/` | ESPnet plugin and launchers |
| `c2dst/wespeaker/` | WeSpeaker plugin, extraction and training launchers, ESPnet-to-WeSpeaker checkpoint converter |
| `recipes/espnet/` | pretraining / LMFT configs, inference config, the paper's scoring scripts (`local/`), `run_c2dst.sh` for `egs2/voxceleb/spk1` |
| `recipes/wespeaker/` | WeSpeaker configs: inference (`c2dst_infer.yaml`), pretraining and LMFT ([`wespeaker_training.md`](wespeaker_training.md)) |
| `tools/export_weights.py` | ESPnet checkpoint to release weight files |
| `tools/export_onnx.py` | weights to one ONNX file, waveform to embedding ([ONNX](#onnx)) |
| `tools/ark_to_npz.py` | WeSpeaker embedding ark to `.npz` for the paper's scoring scripts |
| `tests/` | tests (`python3 -m pytest tests`) |

`recipes/espnet/conf/` has the settings of `configs/` in a form that runs on ESPnet
v.202612.post1: pooling `chn_attn_stat_legacy`, scheduler name in lower case, the GPU-count
comment blocks replaced by one comment, and the inference, cohort, AS-Norm and QMF settings of
`configs/inference/` merged into `decode_full.yaml`. The pretraining batch block is the one the
paper's run used on 4 GPUs (`batch_size` 128, `accum_grad` 12, `num_iters_per_epoch` 25593,
32 per GPU), not the record's active 2-GPU block (64, 24, 51187). Load models from
`recipes/espnet/conf/` (or the built-in default): `C2DST.from_config`, `c2dst.espnet.make_config`
and ESPnet's `SpeakerTask.build_model` with the plugin refuse the record files, whose pooling name
`chn_attn_stat` without an ESPnet version (or with the version of the running ESPnet, which
`spk_train` writes) is ambiguous.

## Results

VoxCeleb1 EER (%) / minDCF (P_target = 0.01), cosine scoring with AS-Norm,
6.92 M parameters as printed in the paper (without the SphereFace2 head); the released model has
6,913,172 (6.91 M).

| Model | QMF | Vox1-O | Vox1-E | Vox1-H |
|---|:-:|---|---|---|
| C2D-ST (pretraining) | | 0.37 / 0.039 | 0.55 / 0.054 | 0.96 / 0.093 |
| C2D-ST + LMFT (released weights) | | 0.31 / 0.034 | 0.44 / 0.045 | 0.80 / 0.077 |
| C2D-ST + LMFT (released weights) | yes | 0.29 / 0.034 | 0.44 / 0.044 | 0.79 / 0.076 |

LMFT is large-margin fine-tuning. These are the paper's values. This code reproduces the
per-set values of the AS-Norm row with the lists it generates, and those of the QMF row with the
paper's cohort and QMF lists ([Weights](#weights), `--paper_lists`); see
[Verification](#verification) for the values with the QMF list this code generates.

## Install

Python >= 3.9, PyTorch >= 2.4 with torchaudio; Triton >= 3.0 for the CUDA kernels.

```bash
pip install .                  # torch, torchaudio, numpy, pyyaml, soundfile
pip install ".[triton]"        # also triton, if your PyTorch did not bring it
pip install ".[onnx]"          # also onnx and onnxruntime, for the ONNX export
```

The Linux CUDA wheels of PyTorch already depend on `triton`, so there `pip install .` gets the
Triton kernels; the `[triton]` extra matters only where PyTorch came without it (for example a
build from source). The Triton kernels need a GPU of compute capability 7.5 (Turing) or newer
(they were tested on sm75 GPUs only: TITAN RTX and RTX 2080 Ti); older GPUs use the PyTorch path.

The tests were run with Python 3.12, PyTorch 2.11 and Triton 3.6. With older versions only part of
them was run: the CPU tests with Python 3.9 and PyTorch 2.4.1 (without the ones that need ESPnet,
WeSpeaker or ONNX), and the model and kernel tests on CUDA with PyTorch 2.4.1 and Triton 3.0.0.
There, bf16 inputs do not compile on GPUs older than sm80; Triton 3.3.1 is the oldest version with
which they did. C2D-ST uses bf16 on those GPUs only when told to: inference and embedding extraction
run in fp32, and training with AMP in fp16 (`amp_dtype: auto` with WeSpeaker).

On CUDA with Triton, neighborhood attention runs as one fused kernel
(`c2dst/nn/na_fused.py`) that does not store the attention weights; the backward pass
recomputes them. `C2DST_NA_FUSED=0` selects the unfused Triton port of the paper's
NATTEN ops (`c2dst/nn/natten_triton.py`) instead. Without Triton (for example on Windows
or CPU) the neighborhood attention runs as plain PyTorch. With the released weights on 40
VoxCeleb1-O utterances, the CPU embeddings differed from those of the fused CUDA path (TITAN
RTX, fp32) by at most 5.3e-5 (absolute; embedding values up to 61), cosine similarity >=
0.99999988. An earlier check, before the RoPE helpers were rewritten, on eight VoxCeleb1
utterances (4–21 s) against both CUDA paths (fused and `C2DST_NA_FUSED=0`) gave at most 4.2e-5
(values up to 57), cosine >= 0.9999998. FlashAttention-2 is used for global and axial
attention when the `flash_attn` package is installed, the inputs are fp16 or bf16 (autocast)
and the GPU is sm80 or newer; otherwise PyTorch SDPA.

Environment variables:

| Variable | Effect |
|---|---|
| `C2DST_NA_FUSED=0` | use the unfused Triton ops (`natten_triton.py`) on CUDA instead of the fused kernel; only the value `0` does this |
| `C2DST_NA_TRITON=0` | no Triton at all: neighborhood attention runs as plain PyTorch (the padded path with gathers) on CUDA too; only the value `0` does this |
| `NA_FUSED_BQ`, `NA_FUSED_TW`, `NA_FUSED_NW` | fused kernel tile: queries per program, tile width (2D), warps; each a power of two (other values raise `ValueError`) |
| `NA_TRITON_BQ`, `NA_TRITON_TW`, `NA_TRITON_NW` | the same for the unfused Triton ops |
| `C2DST_AUTOLOAD=0` | the `.pth` hook (`python -m c2dst.install_pth`) does not register C2D-ST in ESPnet |

ESPnet: install ESPnet v.202612.post1 (`pip install "espnet[train]"` or from source),
then this package, then

```bash
python -m c2dst.install_pth    # register C2D-ST in every Python process (needed for spk.sh)
                               # undo: python -m c2dst.install_pth --remove
                               # (before pip uninstall c2dst; a left-over .pth makes every
                               # Python start print an import error)
```

The scoring scripts in `recipes/espnet/local/` also need scikit-learn (QMF). The speed
perturbation of the pretraining data (`spk.sh` stage 2) calls the `sox` command.

WeSpeaker: install WeSpeaker master from source (`pip install -e .`
in its checkout), then this package. With torchaudio >= 2.9, WeSpeaker's data loader needs
`torchcodec`, and `import wespeaker` fails if s3prl does not import; making the
s3prl / whisper / w2vbert frontend imports in `wespeaker/frontend/__init__.py`
optional (`try` / `except`) is enough.

Tests (`pip install pytest`; from the repository root):

```bash
python3 -m pytest tests
```

Tests are skipped when something they need is missing. The tests of the Triton kernels
(`tests/test_na_fused.py` and some cases of `tests/test_natten_triton.py`) need Triton, a GPU of
compute capability 7.5 or newer and `C2DST_NA_TRITON` not set to `0`; other CUDA cases need only
CUDA. The bf16 cases of `tests/test_na_fused.py` are also skipped on GPUs older than sm80 with
Triton older than 3.3.1. The ESPnet, WeSpeaker and scoring-script tests need that framework
installed, and `tests/test_export_onnx.py` needs `onnx` and `onnxruntime`.

## Weights

The weights are on Hugging Face at
[`roadroller0501/C2D-ST`](https://huggingface.co/roadroller0501/C2D-ST).

| File | Content |
|---|---|
| `c2dst_lmft.pth` | LMFT model, inference only (frontend, encoder, pooling, projector) |
| `c2dst_lmft_with_loss.pth` | the same plus the SphereFace2 head (`loss.*`), for further fine-tuning |
| [`c2dst_lmft.onnx`](https://huggingface.co/roadroller0501/C2D-ST/resolve/main/c2dst_lmft.onnx) | LMFT model for [ONNX Runtime](#onnx), including the log-Mel frontend |

SHA-256 of the released files:

```text
aa3e2ff741d4721a65a112fdb9e1c1c2bb3dbf0aec9f1ec50cb810cbf6f54096  c2dst_lmft.pth
8efe74dd39511cea3d31003b88bf29c92980845ce3cd81522b78c7fe881e8559  c2dst_lmft_with_loss.pth
1924ea5db8a8b4e7cb92935ccd5c3e9044fd1245a9b3e6a13190006c66d51c9e  c2dst_lmft.onnx
```

Check a download with `sha256sum weights/c2dst_lmft.pth` (Linux; macOS `shasum -a 256`), or
save the three lines above as `weights/SHA256SUMS` and run
`cd weights && sha256sum -c --ignore-missing SHA256SUMS` (it checks the files that are there).

Both `.pth` files are plain PyTorch state_dicts with ESPnet key names. To fine-tune further with ESPnet,
start from `c2dst_lmft_with_loss.pth` through `init_param` in a copy of
`recipes/espnet/conf/c2dst_lmft.yaml` (`init_param: [<C2D-ST>/weights/c2dst_lmft_with_loss.pth]`
instead of the pretraining path; not through `spk.sh --spk_args`, which `spk.sh` also passes to
its embedding extraction runs in stage 6, where `--init_param` does not exist). With that conf
and the 5994 VoxCeleb2-dev speakers the file loads strictly, head included. With
`c2dst_lmft.pth` in `init_param` ESPnet would train from a randomly initialised head without
saying so, because it does not report tensors that the file lacks. The pretrained
weights (before LMFT) are not released.

`python tools/export_weights.py --checkpoint exp/<lmft_exp>/2epoch.pth --out_dir <dir>` writes
the two `.pth` files from an epoch file (`2epoch.pth`, `latest.pth`, not `checkpoint.pth`) of your
own LMFT training. The `config.yaml` next to it must describe the released LMFT model; `--config`
names another file, which needs `--allow_config_elsewhere` when it is in another directory.
`<dir>` must not exist yet, and `--name` replaces `c2dst_lmft` in the file names.

```bash
hf download roadroller0501/C2D-ST c2dst_lmft.pth --local-dir weights            # inference
hf download roadroller0501/C2D-ST c2dst_lmft_with_loss.pth --local-dir weights  # with the head
```

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("roadroller0501/C2D-ST", "c2dst_lmft.pth")
```

The paper's cohort and QMF lists are in the same Hugging Face repository, in `lists/`,
without file paths: `cohort_speech_shape` (cohort utterance ids and sample counts),
`qmf_train_speech_shape` (QMF utterance ids and sample counts) and `qmf_train_label` (QMF
trials `<utt1>*<utt2>` and labels), each in the order of the paper's files.
`run_c2dst.sh --paper_lists <dir>` rebuilds the full list set from them ([Evaluate the released
weights](#evaluate-the-released-weights)). SHA-256:

```text
97046fb76a4f8e4e4f3ef4224c3f003e136940e8e3b587f6e3c0dc0bb3e6e809  cohort_speech_shape
adb7dafb32c97f60831fc6f271290c95e3da5368ce3992a0c4423687401a2b12  qmf_train_speech_shape
094447ebd81b1356d83d35503e6c73b9ed4fc2b285aab378c940452f8f22cb71  qmf_train_label
```

These files are derived from VoxCeleb2 metadata (utterance ids, sample counts), which is licensed
under CC BY 4.0, separately from the Apache-2.0 code and weights.

The examples below assume the files are in `<C2D-ST>/weights/` (`weights/` in the
repository root); commands run from another directory (the ESPnet and WeSpeaker recipes)
spell out `<C2D-ST>/weights`.

## Inference (plain PyTorch, CPU or GPU)

```bash
python -m c2dst.infer --ckpt weights/c2dst_lmft.pth enroll.wav test.wav   # prints the cosine score
python -m c2dst.infer --ckpt weights/c2dst_lmft.pth --output emb.npz a.wav b.wav c.wav
```

```python
import torch
from c2dst import load_model
from c2dst.infer import load_audio

model = load_model("weights/c2dst_lmft.pth", device="cpu")   # eval mode
with torch.inference_mode():
    e1 = model(load_audio("enroll.wav"))                      # (1, 192)
    e2 = model(load_audio("test.wav"))
score = torch.nn.functional.cosine_similarity(e1, e2).item()
```

Use a checkpoint only with the `config.yaml` of its own training run (`--config`,
`load_model(ckpt, config)`, `C2DST.from_pretrained(ckpt, config)`; the default is the config of
the released LMFT weights). Pretraining and LMFT weights have the same tensor names and shapes
but another RoPE reference length (`extra_len` 150 and 300), so a wrong pair loads without an
error and gives other embeddings for long utterances. `run_c2dst.sh` stage 3 reads both files
from `--exp_dir` and accepts only a file name as `--inference_model`. It stops when the file or
`config.yaml` is a symbolic link into another directory than the other one; links inside the
experiment directory (ESPnet's `latest.pth`) are fine. A copy of another experiment's weights
cannot be told apart.

Audio and frontend, as in training and evaluation of the paper:

* 16 kHz mono float waveform in [-1, 1]. `load_audio` averages channels and
  resamples other rates with `torchaudio.functional.resample`.
* The whole utterance in one forward pass, no cropping or padding. The model
  normalises each utterance itself (log-Mel mean/variance over time), so do not
  normalise the waveform or the features.
* Frontend: pre-emphasis 0.97, STFT with n_fft 512, Hamming window 400 samples
  (25 ms), hop 160 (10 ms), 80 HTK-Mel bands from 20 to 7600 Hz, log(x + 1e-6),
  per-utterance mean and variance normalisation. The encoder halves the frame
  rate; utterances with more than 300 frames after the stem (about 6 s) use NTK-scaled
  RoPE along time.
* The embedding is the raw projector output (192-d), not L2-normalised. Score
  with cosine similarity.
* Batch only equal-length inputs: statistics pooling runs over all frames.

On CPU an 8 s utterance takes about 2.0 s (16 threads of an i7-6950X, without loading the model);
on a TITAN RTX with Triton about 0.3 s after the first call per length.

## ONNX

Download [`c2dst_lmft.onnx`](https://huggingface.co/roadroller0501/C2D-ST/resolve/main/c2dst_lmft.onnx)
(28.4 MiB) into the working directory. The graph includes the log-Mel frontend. You can run it
without installing PyTorch or cloning this repository.

```bash
pip install onnxruntime numpy soundfile huggingface_hub
hf download roadroller0501/C2D-ST c2dst_lmft.onnx --local-dir .
```

To export your own weights, run the following commands from the repository root. Choose a new
output path if you already downloaded `c2dst_lmft.onnx`.

```bash
pip install ".[onnx]"
python tools/export_onnx.py --ckpt weights/c2dst_lmft.pth --output c2dst_lmft.onnx
```

`--config` is the config of the weights, as for `c2dst.infer` (default: the released LMFT model),
read as UTF-8. A SphereFace2 head in the weight file is left out. Before the file gets its name, the
script compares its embeddings in ONNX Runtime with PyTorch for two inputs, one with fewer attention
frames than `extra_len` and one with more: about 0.25 and 1.5 times `extra_len` with the released
configs. A config for which no input has fewer is refused. The export stops when the embeddings differ
by more than 1e-4 of the largest value. Both sides use the same config, so the comparison cannot
notice weights given with the config of another run (see the warning in
[Inference](#inference-plain-pytorch-cpu-or-gpu)). An existing `--output` is refused, and the output
folder must allow hard links (FAT and exFAT do not).

```python
import numpy as np
import onnxruntime
import soundfile

session = onnxruntime.InferenceSession("c2dst_lmft.onnx", providers=["CPUExecutionProvider"])

def embed(path):
    wav, rate = soundfile.read(path, dtype="float32", always_2d=True)   # (samples, channels)
    if rate != 16000:
        raise ValueError(f"{path}: {rate} Hz, resample it to 16000 Hz first")
    speech = wav.mean(axis=1)[None]                                     # (1, samples)
    if speech.shape[1] < 480 or np.ptp(speech) == 0:
        raise ValueError(f"{path}: fewer than 480 samples or a constant signal")
    return session.run(["embedding"], {"speech": speech})[0][0]         # (192,)

e1, e2 = embed("enroll.wav"), embed("test.wav")
score = float(e1 @ e2 / (np.linalg.norm(e1) * np.linalg.norm(e2)))
```

* Input `speech`: float32, (batch, samples), 16 kHz mono in [-1, 1]. The graph does not resample.
  As with PyTorch, give the whole utterance without normalising it, and batch only inputs of equal
  length.
* Output `embedding`: float32, (batch, 192), not L2-normalised. 192 is
  `projector_conf.output_size` of the released configs. Score with cosine similarity.
* At least 480 samples (0.03 s) with the released configs. The graph does not test this: with fewer
  samples ONNX Runtime fails or returns NaN, where the PyTorch model raises `ValueError`. With other
  frontend or stem settings the shortest input differs.
* A constant signal, such as all zeros, has no meaningful embedding, and the graph and PyTorch give
  unrelated vectors for it (cosine 0.01 for 3 s of the value 0.01).
* Memory grows in steps with the length of the audio and with the batch size. One process on 16
  threads of an i7-6950X, the first run of a new session in each row, with the PyTorch model on the
  same CPU next to it:

| Input | Peak memory | Time | PyTorch time |
|---|---|---|---|
| 3 s | 0.4 GiB | 0.6 s | 0.8 s |
| 20 s | 2.2 GiB | 4.1 s | 5.2 s |
| 30 s | 2.3 GiB | 6.3 s | 8.0 s |
| 40 s | 4.4 GiB | 8.9 s | 10.9 s |
| 60 s | 4.4 GiB | 14.7 s | 17.4 s |
| 90 s | 9.9 GiB | 24.8 s | 26.4 s |
| 120 s | 13.4 GiB | 36.3 s | 36.0 s |
| batch of 6, 10 s each | 4.4 GiB | 11.4 s | 16.5 s |

A session used for several lengths, as in the example, needs more, because ONNX Runtime keeps memory
of earlier runs: 7.2 GiB for 5, 10, 20, 30, 40, 50 and 60 s one after the other (47 s in all), and
3.5 GiB for 28 random lengths of 4 to 20 s (68 s in all). With `enable_cpu_mem_arena = False` in the
`onnxruntime.SessionOptions` of the session the same runs need 4.4 and 1.8 GiB but take 81 and 102 s.

As in the evaluation of the paper, give each utterance whole (the scores of the paper also use
AS-Norm, which the example leaves out). Only when a recording does not fit in memory, cut it into
segments of at most 60 s (4.4 GiB in the table, more in a session that also runs other lengths) and
compute one embedding per segment, which differs from the embedding of the whole recording. Leave out
a last segment of fewer than 480 samples. Audio longer than 69.0 s was not compared with PyTorch, and
ways to combine the embeddings of several segments were not evaluated.

The graph uses opset 17 and operators of the standard ONNX domain only. The export of the released
weights was compared with PyTorch on CPU (PyTorch 2.11.0, onnx 1.24.0, ONNX Runtime 1.32.0, Linux)
for 202 Vox1-O utterances of 4.0 to 69.0 s: 200 random ones (`random.Random(0).sample` of the sorted
utterances of `veri_test2.txt`), the shortest and the longest. The embeddings, with values up to 67,
differ by less than 4.6e-5. Computed in float64, the lowest cosine between the two embeddings of an
utterance exceeds 1 - 4.3e-13, and the cosine scores of all pairs of these utterances differ by at most
3.4e-7. Very quiet audio differs more, because the variance normalisation enlarges rounding errors in
bands that hardly change. This was measured on the first 6 s of the 200 random utterances (81 of them
are shorter and were used whole): scaled by 1/1000 the embeddings differ by at most 4.9 (median
0.011) with a lowest cosine of 0.995; scaled by 1/10000 they differ by up to 432 (median 3.1), and
the lowest cosine is 0.00. The export and its tests also ran with PyTorch 2.4.1, onnx 1.23.2 and ONNX
Runtime 1.23.2 (Python 3.10). The exporter does not require `onnxscript`. We have not tested Windows.

### CUDA inference

We tested `onnxruntime-gpu==1.26.0` on Linux with CUDA 12.8. In an environment with compatible CUDA
and cuDNN libraries, install the GPU package in place of `onnxruntime` and replace the session
creation in the example above with the following code.

```python
options = onnxruntime.SessionOptions()
options.enable_mem_pattern = False
session = onnxruntime.InferenceSession(
    "c2dst_lmft.onnx", sess_options=options, providers=["CUDAExecutionProvider"]
)
if session.get_providers()[0] != "CUDAExecutionProvider":
    raise RuntimeError("ONNX Runtime could not start the CUDA provider")
```

When one session processes many different input lengths, the default memory settings can exhaust
GPU memory. On an RTX 2080 Ti, the default session stopped after 1,222 Vox1-O utterances in sorted
file order. With `enable_mem_pattern = False`, both an RTX 2080 Ti and a TITAN RTX processed all
4,708 utterances in one session each, one utterance at a time. Peak GPU memory usage was about
8.3 GiB on each card. Longer inputs can need more memory. In separate sessions with the default
settings on the TITAN RTX, 60 s and 120 s inputs used about 5.2 and 18.2 GiB respectively and
took 0.67 and 1.65 s per run after warm-up.

We compared both full CUDA runs with PyTorch on GPU using float64 cosine scores for all 37,611 trials
in `veri_test2.txt`, without AS-Norm or QMF. The largest absolute score difference was below
3.6e-7. The [evaluation script](../recipes/espnet/local/calculate_eer_mindcf.py) gave the same
EER (0.3563%) and minDCF (0.0451 at P_target = 0.01) for all three runs.

## ESPnet (v.202612.post1)

`c2dst.espnet.register()` adds to ESPnet's speaker task: frontend
`melspec_torch_fix`, encoder `redimnat1_encoder`, pooling `chn_attn_stat_legacy`,
loss `sphereface2`, preprocessor `spkfull`, scheduler
`cosineannealingwarmuprestartsfix` and `iterator_type: random`. The projector is
ESPnet's own `rawnet3`. ESPnet checkpoints of the paper load unchanged: their `config.yaml`
says `pooling: chn_attn_stat` with `version: '202402'`, and for a model with the C2D-ST encoder
the plugin wraps `SpeakerTask.build_model` so that it builds `chn_attn_stat_legacy` from a config
of ESPnet before 202409. `chn_attn_stat` with a later or missing version stops with an error,
because ESPnet's own `chn_attn_stat` changed in 202409: for example training with the record
confs in `configs/` (`spk_train` sets the version to the running ESPnet's) or
`c2dst.espnet.make_config` on them.

Training and evaluation with the stock VoxCeleb recipe (`egs2/voxceleb/spk1`):

```bash
python -m c2dst.install_pth
mkdir -p <espnet>/egs2/voxceleb/spk1/{conf,local}/c2dst
cp -r recipes/espnet/conf/.  <espnet>/egs2/voxceleb/spk1/conf/c2dst/
cp -r recipes/espnet/local/. <espnet>/egs2/voxceleb/spk1/local/c2dst/
cp recipes/espnet/run_c2dst.sh <espnet>/egs2/voxceleb/spk1/
cd <espnet>/egs2/voxceleb/spk1
./run_c2dst.sh --stage 1 --stop_stage 3 --ngpu 4
```

The audio must already be in the directory `VOXCELEB` of `db.sh`, as 16 kHz wav (VoxCeleb2
converted from m4a; the stock `local/data_prep.py` lists only `.wav` files):

```text
<VOXCELEB>/voxceleb1/dev/<speaker>/<video>/<utterance>.wav
<VOXCELEB>/voxceleb1/test/<speaker>/<video>/<utterance>.wav
<VOXCELEB>/voxceleb2/dev/<speaker>/<video>/<utterance>.wav
```

`local/c2dst/prepare_data.sh`, the first step of stage 1, stops if one of these directories has
no `.wav` file, and when `veri_test2.txt` does not have the 37,611 trials of the official cleaned
list. It downloads the Vox1-O trials (`veri_test2.txt`), MUSAN and RIRS_NOISES to
`VOXCELEB` if they are missing (the archives `musan.tar.gz` and `rirs_noises.zip` too, when only
the extracted folders are there), writes the data directories with the stock `local/data.sh`
(its stages 3 and 4), and copies the MUSAN and RIR lists from `VOXCELEB` to `data/`, where
`spk.sh` reads them. `local/data.sh` uses an existing `musan/` or `RIRS_NOISES/` as it is, so the
script first compares the lists with the numbers of files in the archives (music 660, noise 930,
speech 426, small and medium rooms 40,000) and stops when one differs, for example after an
interrupted extraction; it does not remove the folder. For another trial list or another set of
files, run it with `--num_trials_o`, `--num_musan_{music,noise,speech}` or `--num_rirs`, then the
`spk.sh` command of stage 1 in `run_c2dst.sh`, which itself calls the script without options.

Stage 1 prepares data and pretrains for 20 epochs on VoxCeleb2 dev with speed
perturbation (`exp/spk_c2dst_pretrain_raw_sp`), stage 2 fine-tunes for 2 epochs
(`exp/spk_c2dst_lmft_raw`, initialised from stage 1 through `init_param`). Stage 3
scores `latest.pth` of `--exp_dir` (default `exp/spk_c2dst_lmft_raw`). It needs
`dump/raw/voxceleb2_dev` formatted without speed perturbation (stage 2 does this; stage 1 alone
formats only `voxceleb2_dev_sp`) and the test sets in `dump/raw`; when they are missing it stops
and prints the `spk.sh` command that formats them, for example before scoring the pretrained
model after stage 1. Running stage 1 again after an interruption prepares and formats the data
and collects the statistics again before the training resumes from its last epoch; to continue
only the training, run the `spk.sh` command of stage 1 in `run_c2dst.sh` with `--stage 5
--stop_stage 5` instead of `--stage 2 --stop_stage 5`.

1. It writes the AS-Norm cohort list and the QMF training trials (NumPy seed 0) to
   `dump/raw/voxceleb2_dev/c2dst_lists`. Existing list files are never overwritten. A
   complete set without its marker (`.cohort_done`, `.qmf_done`), for example the paper's
   lists copied there, is used as it is and gets the marker; an incomplete set, an empty list or
   a marker with another value than the three below stops the run (move the directory away to
   generate new lists). The sets already there are both checked before anything is written. Then
   the cohort set is written first (or gets its marker, `adopted`, if it had none) and the QMF
   set after it. A generator writes into a temporary directory, and its files are moved in when
   it has finished and its lists are not empty. When the QMF generator fails or gives an empty
   list, the run stops and the cohort set stays; the next run uses it and generates only the QMF
   set. These lists are not compared with the data: after changing `dump/raw/voxceleb2_dev` or
   the cohort / QMF settings of `decode_full.yaml`, move `c2dst_lists` away and run stage 3
   again. With `--paper_lists <dir>` it
   does not generate: `local/c2dst/paper_lists.py` rebuilds the paper's lists from the three
   files of `<dir>` with the paths of `dump/raw/voxceleb2_dev/wav.scp`, and the run stops if an
   utterance id is missing there or if a complete set already in `c2dst_lists` differs from the
   rebuilt one. With `--paper_lists`, files and markers are written only when both the cohort and
   the QMF set have passed; a run that stops at these checks leaves `c2dst_lists` as it was. The
   markers record the kind of the set (`paper`, `generated`, or `adopted` for a set found without
   marker); a run without `--paper_lists` stops on lists made with it instead of using them.
2. It extracts full-length embeddings of the test sets, the cohort and the QMF trials with
   `c2dst.espnet.spk_embed_extract`, one process per GPU, into `<exp_dir>/inference_c2dst`.
   First it loads the model file strictly into the model of `config.yaml`
   (`C2DST.from_pretrained`) and stops if that fails: ESPnet's extractor loads non-strictly, so
   a training checkpoint (`{"model": ...}`) or keys with a `module.` prefix would otherwise give
   embeddings of the initial weights. `C2DST` has only the parts listed in `REGISTRY` of
   `c2dst/model.py`, so stage 3 takes only models made of them: frontend `melspec_torch_fix`,
   encoder `redimnat1_encoder`, pooling `chn_attn_stat_legacy` (or `chn_attn_stat` in a config of
   ESPnet before 202409), projector `rawnet3`, loss `sphereface2`, and no `specaug` or
   `normalize`. A model with another loss or pooling, for example `aamsoftmax` or `mean`, stops
   it here, before the extraction (`KeyError: "unknown loss 'aamsoftmax'; available:
   ['sphereface2']"`); the loss does not count when the model file has no `loss.*` tensors.
   Extract such a model with `python -m c2dst.espnet.spk_embed_extract` (command below), the test
   sets, the cohort and the QMF utterances each into its own `--output_dir`, and then run the
   scoring commands of stage 3 by hand. The launcher does not check that all GPUs take the same
   attention path and writes no `.stamp`: use GPUs of one kind for all lists, and extract again
   after changing the model or the code. In stage 3, an existing `.npz` is reused only when its
   `.stamp` file holds the same md5 of the model file, `config.yaml`, `decode_full.yaml`, the
   utterance list and the `.py` sources of the imported `c2dst` package, and the same
   neighborhood-attention path as the model decides it
   (`c2dst.nn.attention.model_na_path`: CPU; CUDA without Triton, i.e. no Triton, a GPU older
   than sm75, `C2DST_NA_TRITON=0` or a head dim above 128; or the `C2DST_NA_FUSED` setting). Of
   the list only the text is compared, i.e. the ids and paths, not the audio: after changing audio
   files under the same paths, pass `--reextract true`, which extracts again. Each run writes its
   shards to a new `<name>.shards.XXXXXX` directory (the merged shard files are deleted, the logs
   stay; old shard and `.tmp_*` list directories are not removed automatically); when one shard
   fails, the others are stopped. Two stage-3 runs at the same time on one `exp_dir` or on the
   same list directory are not supported. The merged keys must equal the ids of the list, and an
   utterance id that has different paths in two test sets stops the run.
3. It runs cosine scoring, AS-Norm, QMF and EER / minDCF with the scripts in
   `local/c2dst` and writes `<exp_dir>/inference_c2dst/<test set>_metrics_{raw,scorenormed,qmf}`.
   There is one set of result files per `exp_dir`: a run with another `--inference_model`
   overwrites them.

Stage 3 does not use `spk.sh` stages 6-8. The stock ESPnet scoring scripts compute
these steps differently (negative Euclidean distance instead of cosine, other QMF features,
minDCF with P_target = 0.05) and give different QMF numbers.

The stock data preparation makes Vox1-O only. Vox1-E and Vox1-H use utterances of VoxCeleb1 dev
and test, so their data directories hold both. `recipes/espnet/local/make_vox1_eh.sh` builds them
from the same sources as the in-house tree: the trial files from `list_test_all2.txt` /
`list_test_hard2.txt` (downloaded if missing; the script stops when a list does not have the official 579,818 / 550,894
trials) with the stock `local/convert_trial.py` on the
`wav.scp` of `data/voxceleb1_dev` plus `data/voxceleb1_test` (both made by `local/c2dst/prepare_data.sh`,
i.e. stage 1), and `wav.scp` / `utt2spk` of those two directories restricted to the utterances of the
set's trials (the in-house sets kept all 153,516; the ids and paths are the same, there are only
fewer to extract), `spk2utt` from `utt2spk`. In `egs2/voxceleb/spk1`, after stage 1:

```bash
local/c2dst/make_vox1_eh.sh                     # --lists_dir <dir>: where the trial lists are
./spk.sh --feats_type raw --skip_train true --stage 3 --stop_stage 3 \
    --test_sets "voxceleb1_test_e voxceleb1_test_h"
./run_c2dst.sh --stage 3 --stop_stage 3 \
    --test_sets "voxceleb1_test voxceleb1_test_e voxceleb1_test_h"
```

The `spk.sh` format step (`scripts/audio/format_wav_scp.sh`, `--nj` jobs, 32 by default) reads
the whole audio of every line of `trial.scp` and `trial2.scp`, i.e. both utterances of each trial:
2 x 579,818 reads for Vox1-E and 2 x 550,894 for Vox1-H, although the sets have only 145,160 and
137,924 distinct utterances. Files that are already 16 kHz in the `--audio_format` of `spk.sh`
(`wav` by default) and its default sample format (16-bit PCM for wav) are kept in place; other audio is written to `dump/raw/<set>/data`, once per
trial line. For the time, scale your `wav.scp` format step: in the in-house tree the same
script read about 260 VoxCeleb1 flac files per second per job.

`batch_size` in the configs is global: each GPU gets `batch_size / ngpu` utterances, which is
also the BatchNorm batch. The configs are those of the paper's runs on 4 GPUs: pretraining
128 (32 per GPU) × `accum_grad` 12, LMFT 64 (16 per GPU) × 6. With another GPU count keep
32 / 16 per GPU and `batch_size * accum_grad` (1536 pretraining, 384 LMFT), and set
`num_iters_per_epoch` to floor(training utterances / `batch_size`), one full pass
(3,276,027 utterances for pretraining, 1,092,009 for LMFT): for example pretraining on 3 GPUs
with 96 × 16 and 34125, as in part of the paper's run. `iterator_type: random` raises for a
larger value (it would repeat utterances within an epoch), and for a smaller one (a partial
epoch) from epoch 2 on.

Memory of one pretraining step on a 24 GB TITAN RTX (3 s crops, the ESPnet model, peak
reserved by PyTorch): 32 utterances with float16 AMP 18.7 GiB, 16 utterances in float32
16.3 GiB; 32 utterances in float32 ran out of memory. The paper's 32 per GPU therefore needs
AMP on 24 GB GPUs; spreading the global batch over more GPUs lowers the memory per GPU only by
lowering the per-GPU (BatchNorm) batch.

The paper models were trained with bfloat16 AMP on GPUs with native bf16 (Ampere or newer).
PyTorch also reports bf16 support on older GPUs, where it is emulated and slower than fp32, so
on GPUs without native bf16 the plugin makes ESPnet's training epochs of a C2D-ST model use
float16 with GradScaler: it empties ESPnet's `autocast_args` for the duration of
`Trainer.train_one_epoch` of a model that contains the C2D-ST encoder and restores them
afterwards. Validation runs in fp32 (the speaker task's `SpkTrainer.validate_one_epoch` does not
autocast). Other ESPnet models keep bfloat16. When training starts from random weights with
float16, the first scale of GradScaler (65536) can be too large: ESPnet logs `The grad norm is
nan. Skipping updating the model.`, skips the update and the learning-rate step, and the scale is
halved until the gradients are finite. In a run with batch 4 on an RTX 2080 Ti the first 4 updates
were skipped (scale 65536 to 4096) and the ninth (2048), then none up to the end (32 mini-batches).

Without the `.pth` hook, use the launchers, which take the same arguments as the
ESPnet binaries:

```bash
python -m c2dst.espnet.spk_train --config conf/c2dst/c2dst_pretrain.yaml ...
python -m c2dst.espnet.spk_embed_extract --config conf/c2dst/decode_full.yaml \
    --spk_train_config exp/spk_c2dst_lmft_raw/config.yaml --spk_model_file exp/spk_c2dst_lmft_raw/latest.pth \
    --data_path_and_name_and_type dump/raw/voxceleb1_test/wav.scp,speech,sound \
    --shape_file dump/raw/voxceleb1_test/wav.scp --valid_batch_type unsorted \
    --fold_length 120000 --output_dir exp/spk_c2dst_lmft_raw/embed --use_preprocessor true --ngpu 1
```

### Evaluate the released weights

Stage 3 needs an experiment directory with a `config.yaml` (written by `spk_train`) and the
model file. For the released weights, without training, in `egs2/voxceleb/spk1` after the
copy steps above:

```bash
# data only: prepare data/ and format it (spk.sh stage 3); no speed perturbation
local/c2dst/prepare_data.sh
./spk.sh --feats_type raw --train_set voxceleb2_dev --valid_set voxceleb1_test \
    --cohort_set voxceleb2_dev --test_sets voxceleb1_test --speed_perturb_factors "" \
    --spk_config conf/c2dst/c2dst_lmft.yaml --stage 3 --stop_stage 3
mkdir -p exp/c2dst_released
python -m c2dst.espnet.make_config --conf conf/c2dst/c2dst_lmft.yaml \
    --output exp/c2dst_released/config.yaml          # --spk_num 5994 (default)
cp <C2D-ST>/weights/c2dst_lmft.pth exp/c2dst_released/
./run_c2dst.sh --stage 3 --stop_stage 3 --ngpu <N> --exp_dir exp/c2dst_released \
    --inference_model c2dst_lmft.pth            # <N>: GPUs to use (default 4; 0 = CPU)
```

For the paper's QMF numbers, add `--paper_lists <C2D-ST>/weights/lists` with the list files of
the Hugging Face repository in that directory
(`hf download roadroller0501/C2D-ST --include "lists/*" --local-dir <C2D-ST>/weights`). Stage 3
then rebuilds the paper's cohort and QMF lists in `dump/raw/voxceleb2_dev/c2dst_lists` instead
of generating them; if that directory already holds generated lists, move it away first.

`make_config` parses the conf with ESPnet's parser after registering C2D-ST, so the file has
the same keys and defaults as one written by `spk_train`, and builds the model from it before
writing. Pass Vox1-E/-H with `--test_sets` as described above.

`c2dst.espnet.spk_embed_extract` uses the ESPnet 202402 extractor: it also reads a
plain `wav.scp` (the stock one needs trial pairs) and runs under bf16 autocast on
sm80+ GPUs only when `--use_amp true` is passed to it (the training config's `use_amp` does
not carry over: the extractor's own `--use_amp`, default false, replaces it). Stage 3 and the
paper extract in fp32. Before the extraction it stops in three cases. The config has the C2D-ST
encoder and `--spk_model_file` does not load strictly into the model ESPnet builds from it
(ESPnet's own losses and poolings are accepted here, unlike in stage 3; only the whole loss may
be missing). `--output_dir` already holds `embeddings*.npz`, the unmerged files of an unfinished
run, which ESPnet would merge into the new result. `--output_dir` contains `*`, `?` or `[`,
which ESPnet reads as a pattern when it merges and deletes those files. For several GPUs,
pass `--ngpu N --multiprocessing_distributed true` as `spk.sh` does; stage 3 of `run_c2dst.sh`
instead runs one single-GPU process per GPU and merges the outputs. The released weights are an
ESPnet state_dict: `--spk_model_file <C2D-ST>/weights/c2dst_lmft.pth` works for extraction with
any `config.yaml` written by `spk_train` or `c2dst.espnet.make_config` from `c2dst_lmft.yaml`.
`C2DST.from_pretrained` also accepts a recipe conf without `spk_num`: with the head file it
takes the class count from `loss.weight` (rows / 3 with `jt`).

### Scoring scripts

`recipes/espnet/local/` holds the scoring scripts of the in-house ESPnet 202402 tree that
produced the paper's numbers. Each file starts with a comment that says how it differs from
stock ESPnet and what the release changed. `calculate_eer_mindcf.py` reports `nontrg_mean` as
the mean (it printed the standard deviation; EER and minDCF unchanged), `spk_apply_score_norm.py`
stops with an error for a cohort of fewer than 2 entries or a zero / non-finite cohort standard
deviation (and fixes a typo in a message), `spk_calculate_scores_from_embeddings.py` accepts an
output path without a directory, and `generate_cohort_list.py` drops two unused variables; none
of these changes the paper's numbers. `generate_qmf_train_list.py` sorts the utterances it draws
non-target trials from (the paper's run listed Python sets in hash-seed order), so its QMF list
is the same on every run but differs from the paper's in the non-target trials
([Verification](#verification)).

| Script | Step |
|---|---|
| `generate_cohort_list.py` | AS-Norm cohort: 10 utterances per VoxCeleb2-dev speaker |
| `generate_qmf_train_list.py` | QMF training trials from VoxCeleb2 dev |
| `spk_calculate_scores_from_embeddings.py` | cosine scores |
| `spk_apply_score_norm.py` | AS-Norm |
| `spk_apply_qmf_func.py` | QMF (logistic regression on score, durations and embedding norms) |
| `calculate_eer_mindcf.py` | EER and minDCF (P_target = 0.01) |
| `paper_lists.py` | the paper's lists without paths (`strip`) and back with local paths (`rebuild`, `--paper_lists`); added for the release |

`prepare_data.sh` (data directories and augmentation lists) and `make_vox1_eh.sh` (Vox1-E/-H
data directories) in the same directory are data-preparation helpers added for the release (see
above), not the paper's scripts.

## WeSpeaker (master)

Training with WeSpeaker is described in [`wespeaker_training.md`](wespeaker_training.md).
`c2dst.wespeaker.register()` adds model `C2DST` and frontend `melspec_torch_fix`
to WeSpeaker. Convert the released weights and extract full-length embeddings
(batch 1) from `examples/voxceleb/v2` after its data stages (1 and 2):

```bash
cp <C2D-ST>/recipes/wespeaker/conf/c2dst_infer.yaml conf/
python -m c2dst.wespeaker.convert_espnet --checkpoint <C2D-ST>/weights/c2dst_lmft.pth \
    --config conf/c2dst_infer.yaml --output exp/C2DST/models/avg_model.pt
python -m c2dst.wespeaker.extract --config conf/c2dst_infer.yaml \
    --model_path exp/C2DST/models/avg_model.pt --data_type shard \
    --data_list data/vox1/shard.list --embed_ark exp/C2DST/embeddings/vox1/xvector.ark \
    --batch_size 1 --num_workers 1
```

The stock `local/score.sh` / `local/score_norm.sh` score these embeddings with WeSpeaker's own
cohort, AS-Norm and no QMF, so they give other numbers than the paper's scoring. Without
`--num_class` the converted checkpoint has no SphereFace2 head, which extraction does not
need. `--num_class N` keeps the head (`c2dst_lmft_with_loss.pth` or an ESPnet checkpoint)
with the first N rows of its weight, N between 1 and the rows in the file (5994 for the
speakers at speed 1.0). WeSpeaker's `extract.py` runs
on a CUDA GPU only. Its VoxCeleb1 test embeddings differ from those of ESPnet stage 3 by at most
4.0e-5 (absolute; [Verification](#verification)).

The paper's scoring with WeSpeaker embeddings: extract the test utterances, the cohort and the
QMF trials (the lists of `run_c2dst.sh` stage 3, in ESPnet's `id path` format) with WeSpeaker's
`extract.py` (batch 1, `raw` data lists), convert each ark to an `.npz` keyed by utterance id
with `tools/ark_to_npz.py`, and score with the scripts of `recipes/espnet/local/` as stage 3
does. The example reads the lists in `$E/dump/raw/voxceleb2_dev/c2dst_lists`, so they must be
there first. For the paper's QMF values, build the paper's lists: `run_c2dst.sh` stage 3 with
`--paper_lists`, or `python local/c2dst/paper_lists.py rebuild <C2D-ST>/weights/lists
dump/raw/voxceleb2_dev/wav.scp dump/raw/voxceleb2_dev/c2dst_lists` in `$E`. Lists that stage 3
generated give the values of the row "generated by this code" in [Verification](#verification)
instead. The scoring scripts import `espnet2` (`spk_apply_score_norm.py`,
`calculate_eer_mindcf.py`), so the scoring part runs in an environment with ESPnet installed
(the ESPnet setup above); extraction needs only WeSpeaker. ESPnet's `wav.scp` and trial files
may hold paths relative to the recipe directory, so
the extraction lists below are made absolute and the scoring runs from that directory. The
WeSpeaker check in [Verification](#verification) was run on both neighborhood-attention paths:
the fused kernel (the CUDA default) and the unfused Triton path (`C2DST_NA_FUSED=0`). Save this
as a script and run it with `bash` from `examples/voxceleb/v2`. It stops at the first failing
command, and every run writes to a new directory, so no file of an earlier run is scored:

```bash
set -euo pipefail
E=<espnet>/egs2/voxceleb/spk1   # absolute path
O=$PWD/emb_$(date +%Y%m%d_%H%M%S); L=dump/raw/voxceleb2_dev/c2dst_lists; mkdir $O
cat $E/dump/raw/voxceleb1_test{,_e,_h}/wav.scp | sort -u > $O/test.scp   # the test sets used
cp $E/$L/cohort.scp $O/cohort.scp; cp $E/$L/qmf_train_wav.scp $O/qmf.scp
for n in test cohort qmf; do
    awk -v e=$E '{p = $2; if (p !~ /^\//) p = e "/" p
        printf "{\"key\": \"%s\", \"wav\": \"%s\", \"spk\": \"x\"}\n", $1, p}' \
        $O/$n.scp > $O/$n.list
    python -m c2dst.wespeaker.extract --config conf/c2dst_infer.yaml \
        --model_path exp/C2DST/models/avg_model.pt --data_type raw --data_list $O/$n.list \
        --embed_ark $O/$n/xvector.ark --batch_size 1 --num_workers 1
    python <C2D-ST>/tools/ark_to_npz.py $O/$n/xvector.ark $O/${n}_embeddings.npz --list $O/$n.scp
done
cd $E   # relative paths in the trial and QMF lists (QMF reads durations from the audio)
S=local/c2dst; u2s=dump/raw/voxceleb2_dev/utt2spk; conf=conf/c2dst/decode_full.yaml
python $S/spk_calculate_scores_from_embeddings.py $O/qmf_embeddings.npz $L/qmf_train_label $O/qmf_raw
python $S/spk_apply_score_norm.py $O/qmf_raw $O/qmf_embeddings.npz $O/cohort_embeddings.npz $u2s $O/qmf_sn $conf 0
for t in voxceleb1_test voxceleb1_test_e voxceleb1_test_h; do
    T=dump/raw/$t
    python $S/spk_calculate_scores_from_embeddings.py $O/test_embeddings.npz $T/trial_label $O/${t}_raw
    python $S/spk_apply_score_norm.py $O/${t}_raw $O/test_embeddings.npz $O/cohort_embeddings.npz $u2s $O/${t}_sn $conf 0
    python $S/spk_apply_qmf_func.py $L/qmf_train.scp $L/qmf_train2.scp $O/qmf_sn $O/qmf_embeddings.npz \
        $T/trial.scp $T/trial2.scp $O/${t}_sn $O/test_embeddings.npz $O/${t}_qmf
    for m in sn qmf; do
        python $S/calculate_eer_mindcf.py $O/${t}_$m $O/${t}_metrics_$m
        echo "$t $m: $(tail -1 $O/${t}_metrics_$m)"
    done
done
```

## Differences from the code the paper was trained with

| Change | Reason |
|---|---|
| NATTEN unfused ops (`na1d_qk/av`, `na2d_qk/av` with `rpb`) re-implemented in Triton with a PyTorch fallback (`c2dst/nn/natten_triton.py`) | removed in NATTEN >= 0.20, and NATTEN 0.17 does not build with current PyTorch |
| on CUDA, a fused kernel (`c2dst/nn/na_fused.py`) computes the same attention with fp32 logits and online softmax, without storing the weights | LMFT steps in float16 20–22% faster with 17–18% less GPU memory than the unfused port (TITAN RTX, RTX 2080 Ti; measured with the earlier fused backward described in [Verification](#verification)); embeddings match those of the unfused path: over all VoxCeleb1 test utterances the lowest fused-vs-unfused cosine was 0.9999997 (LMFT weights, WeSpeaker extractor) and 0.9999996 (pretrained weights, ESPnet stage 3), both measured before the RoPE helpers were rewritten |
| FlashAttention optional, PyTorch SDPA otherwise | FlashAttention-2 needs sm80+ and fp16/bf16 |
| pooling registered as `chn_attn_stat_legacy` | ESPnet >= 202409 changed the global standard deviation of `chn_attn_stat` |
| encoder returns `(frames, frame_lengths)` and loss returns `(loss, None, None)` inside ESPnet | ESPnet >= 202409 interfaces |
| pre-emphasis as two multiply-adds instead of `conv1d` | same result; cuDNN 9 re-plans that conv for every new length |
| `spkfull`, `random` iterator, `cosineannealingwarmuprestartsfix` shipped as plugin code | they were in the in-house ESPnet tree, not in ESPnet |
| `random` iterator: DataLoader worker seeds include the rank (`epoch + seed + worker_id + 1000003 * rank`) | the paper code used the same worker seeds on every rank, so all GPUs drew the same augmentation and crop random numbers; on one GPU the seeds are unchanged |
| `random` iterator: `num_iters_per_epoch` above one pass raises, below one pass raises from epoch 2 on | above: utterances repeated within an epoch; below, from epoch 2: the code sliced a new permutation at the previous offset (batches repeated or skipped). The paper configs use exactly one pass per epoch |

The encoder keeps only the released configuration: `encoder_conf` keys that
selected between research variants accept only the released value. The ablation
models of Tables 2–4 are not in this code; `configs/ablations/` is a record of their
settings.

## Verification

Evaluation of the released LMFT weights with this code: EER (%) / minDCF (P_target = 0.01) from
`run_c2dst.sh` stage 3 (full-length extraction in fp32, the scoring in `recipes/espnet/local/`).

| Scoring | Cohort and QMF lists | Vox1-O | Vox1-E | Vox1-H |
|---|---|---|---|---|
| AS-Norm | generated by this code (the cohort list equals the paper's) | 0.308 / 0.0338 | 0.438 / 0.0452 | 0.798 / 0.0769 |
| AS-Norm + QMF | the paper's | 0.293 / 0.0339 | 0.440 / 0.0440 | 0.793 / 0.0762 |
| AS-Norm + QMF | generated by this code | 0.293 / 0.0346 | 0.441 / 0.0442 | 0.797 / 0.0766 |

These values come from the commands of [Evaluate the released
weights](#evaluate-the-released-weights) (`--paper_lists` for the paper's lists) on the fused
kernel, the CUDA default, one RTX 2080 Ti per run. The first two rows match the per-set values
of the two LMFT rows of Table 1 (0.31 / 0.034, 0.44 / 0.045, 0.80 / 0.077 and 0.29 / 0.034, 0.44
/ 0.044, 0.79 / 0.076). The third decimal of Vox1-H with QMF depends on the run: its EER was
0.7934 here and 0.7935 before the RoPE helpers were rewritten (the fused kernel on two RTX 2080
Ti and the unfused Triton path, `C2DST_NA_FUSED=0`, gave 0.7935 / 0.07621), and from WeSpeaker
0.7935 and 0.7931 (below). The test embeddings of the pairs of these runs that were compared
differ by at most 6.3e-5 (cosine >= 0.9999997; the RoPE rewrite alone: at most 4.8e-5). With the
generated lists, Vox1-H with QMF gave 0.7971 here and 0.7985 before the rewrite. All other
values of the table were the same to the precision shown in all of these runs. The table's Avg
columns were not recomputed: the EERs of the first two rows average 0.515 (AS-Norm) and 0.509
(AS-Norm + QMF), while the table prints 0.517 and 0.507, the means of its two-decimal per-set
values (0.31, 0.44, 0.80 and 0.29, 0.44, 0.79).

AS-Norm uses only the cohort list. `generate_cohort_list.py` writes the paper's cohort list byte
for byte from the formatted VoxCeleb2-dev data (`dump/raw/voxceleb2_dev`), so the AS-Norm row is
reproduced with lists this code generates. The QMF row needs the paper's QMF training list
(published with the weights, see [Weights](#weights)). The paper's lists without paths rebuild
the paper's list files byte for byte (`paper_lists.py rebuild` with the VoxCeleb2-dev `wav.scp`
of the paper's machine; with another path prefix they differ only in the prefix), and stage 3
with `--paper_lists` gives the second row (Vox1-O / E / H: 0.2925 / 0.03393, 0.4398 / 0.04400,
0.7934 / 0.07621). A rerun in the same directory without `--paper_lists` stops (the list markers
record `paper`). The paper's run of
`generate_qmf_train_list.py` listed Python sets, whose order depends on the interpreter's hash
seed, so that list cannot be regenerated. The released generator sorts those sets, and its
output no longer depends on the hash seed: runs with `PYTHONHASHSEED` 1, 4242 and unset wrote
identical lists (Python 3.12). Its target trials and its utterance list (`qmf_train_wav.scp`)
equal the paper's; its non-target trials differ.

WeSpeaker: the released weights converted with `c2dst.wespeaker.convert_espnet`, extracted with
WeSpeaker's `extract.py` and scored as described in [WeSpeaker (master)](#wespeaker-master)
(paper's scoring scripts, the paper's cohort and QMF lists), fused kernel, one TITAN RTX: the
AS-Norm row and Vox1-O / -E with QMF equal the table above to the third decimal; Vox1-H with QMF
gave 0.794 / 0.0762 (EER 0.7935, against 0.7934 from ESPnet). Its test embeddings differ from the
ESPnet ones by at most 4.0e-5 (absolute; values up to 87), cosine >= 0.99999976 (all 153,516
VoxCeleb1 test utterances). Before the RoPE helpers were rewritten, WeSpeaker gave the twelve
values of the first two rows with 0.794 for Vox1-H with QMF on the unfused Triton path
(`C2DST_NA_FUSED=0`, three GPUs: two RTX 2080 Ti and a TITAN RTX) and 0.793 (EER 0.7931) on the
fused kernel; the fused WeSpeaker test embeddings of that code differed from the unfused ones by
at most 6.3e-5, cosine >= 0.9999997. WeSpeaker's stock
`score.sh` / `score_norm.sh` give different numbers.

The pretrained weights (not released) gave 0.372 / 0.0389, 0.552 / 0.0536 and 0.960 / 0.0932
with AS-Norm, the pretraining row of Table 1 (`run_c2dst.sh` stage 3 with the paper's lists,
fused kernel, one RTX 2080 Ti; 0.3723 / 0.03893, 0.5523 / 0.05362, 0.9597 / 0.09323). Before the
RoPE helpers were rewritten, the unfused Triton path and the fused kernel (two RTX 2080 Ti) gave
the same values to four digits; those fused and unfused test embeddings differed by at most
5.1e-5 (absolute; values up to 84), cosine >= 0.9999996.

Training code was checked with partial runs only. All of them ran before the RoPE helpers were
rewritten, the first three also before the fused kernel existed, on the unfused Triton path (what
`C2DST_NA_FUSED=0` selects now):

* LMFT, this code against the original code, fp32: the loss matched within 0.05 over 9,600
  batches.
* LMFT at the paper's batch size with float16 on one TITAN RTX, 2,400 of 136k iterations: the
  loss followed the original log and the learning rate was identical.
* Pretraining on speed-perturbed data, this code against the original code, 3,000 batches: the
  loss matched within 0.16.
* LMFT with float16, fused kernel against the unfused Triton path (`C2DST_NA_FUSED=0`), same
  data and seed, 300 batches. Batch 16 on one TITAN RTX: the loss of each 50 batches was 1.803,
  1.861, 1.787, 1.584, 1.661, 1.629 (fused) and 1.803, 1.861, 1.787, 1.583, 1.661, 1.630
  (unfused), at most 0.001 apart; the mean over the 300 batches was 1.721 for both. Batch 4 on
  one RTX 2080 Ti: at most 0.026 apart per 50 batches, mean 4.416 for both. The fused backward of
  these runs took one term of the logit gradients from the output rounded to float16; it is now
  computed in float32.

The RoPE rewrite changes the training step by rounding only. On one batch of four synthetic
waveforms (6 s and 3 s crops, training mode, released weights with the head) the old and the new
helpers give the same loss to 2e-6 in fp32, with ‖Δg‖/‖g‖ at most 1.5e-5 over all gradients (CPU
and RTX 2080 Ti). In float16 (RTX 2080 Ti) ‖Δg‖/‖g‖ is 3.8e-2 (6 s) and 2.4e-2 (3 s); the float16
and float32 gradients of the same code differ by 2.0e-2 to 5.4e-2 there.

After the rewrite, pretraining was run for 2 epochs on synthetic audio only: 64 utterances of 8
made-up speakers, batch 4, 16 updates per epoch, `c2dst_pretrain.yaml` with a shorter schedule
(peak learning rate 0.001), with noise and RIR augmentation, `use_amp: true` (float16) and the
fused kernel on one RTX 2080 Ti. It ran to the end, and `latest.pth` loads strictly, head
included. This shows that the training code runs, not what accuracy it reaches. A test
(`tests/test_espnet_train.py`) runs one such epoch of 3 updates on CPU in float32, with fewer 1D
blocks.

Full training was not rerun. Windows is untested.

## License

Apache License 2.0 ([LICENSE](../LICENSE)), for the code and the released weights. Parts
are adapted from MIT-licensed code: the stage aggregation in `c2dst/nn/layers.py` (`reorder`,
`to1d`, `weight1d`, `weight2d`) from ReDimNet, the learning-rate scheduler
(`c2dst/espnet/scheduler.py`, and the same schedule in `c2dst/wespeaker/scheduler.py`) from
pytorch-cosine-annealing-with-warmup, and `c2dst/nn/natten_triton.py` / `na_fused.py`
re-implement NATTEN 0.17. `DropPath` in `layers.py` is adapted from timm (Apache 2.0). The
notices are in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). The paper's cohort and QMF list files
(published with the weights) are derived from VoxCeleb2 metadata, licensed under CC BY 4.0,
and are not covered by the Apache License.
