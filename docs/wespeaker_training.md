# WeSpeaker training

C2D-ST can be trained with stock WeSpeaker (master, tested at commit 9fecd6c in the
`spk_latest:202612` image, torch 2.11). The launcher `c2dst.wespeaker.train` does not patch the
WeSpeaker tree: it takes the arguments of `wespeaker/bin/train.py` and replaces four names inside
that module at start-up: `run_epoch` (the update loop), `Dataset` (the data pipeline),
`save_checkpoint` (it also writes `model_<epoch>.c2dst.json` with the update count) and
`load_checkpoint` (it stops when a file lacks tensors of the C2D-ST model). Before that
`c2dst.wespeaker.register()` adds C2D-ST to WeSpeaker's model, frontend, projection, optimizer and
scheduler lookup in the running process and supplies `torchaudio.sox_effects` (speed perturbation)
when torchaudio lacks it. With torchaudio >= 2.9 the edit of the frontend imports in
`wespeaker/frontend/__init__.py` described in [`code.md`](code.md#install) is still needed.
The paper models were trained with ESPnet; WeSpeaker training has only been checked with the
partial runs listed at the end of this page.

## Running

From `examples/voxceleb/v2` after its data stages (1 and 2), with the c2dst package installed:

```bash
cp <C2D-ST>/recipes/wespeaker/conf/c2dst_{pretrain,lmft}.yaml conf/
# augmentation lists as in the ESPnet recipe: RIRS_NOISES small + medium rooms, MUSAN per category
grep -E "simulated_rirs/(smallroom|mediumroom)/" data/rirs/wav.scp > data/rirs/wav.scp.espnet
for c in speech noise music; do grep "^$c/" data/musan/wav.scp > data/musan/$c.scp; done
#   (dataset_args.espnet_aug.rir_scp in c2dst_pretrain.yaml reads data/rirs/wav.scp.espnet)

# pretraining: 4 GPUs x 32 utterances x accum_grad 12 = 1536 per update
torchrun --nproc_per_node=4 -m c2dst.wespeaker.train --config conf/c2dst_pretrain.yaml \
    --exp_dir exp/C2DST --gpus "[0,1,2,3]" --data_type shard \
    --train_data data/vox2_dev/shard.list --train_label data/vox2_dev/utt2spk

# LMFT from the final pretraining epoch: 4 x 16 x 6 = 384 per update
mkdir -p exp/C2DST-LM/models && cp exp/C2DST/models/model_20.pt exp/C2DST-LM/models/model_0.pt
torchrun --nproc_per_node=4 -m c2dst.wespeaker.train --config conf/c2dst_lmft.yaml \
    --exp_dir exp/C2DST-LM --gpus "[0,1,2,3]" --data_type shard \
    --train_data data/vox2_dev/shard.list --train_label data/vox2_dev/utt2spk \
    --checkpoint exp/C2DST-LM/models/model_0.pt
```

`--reverb_data` / `--noise_data` are not passed: the configs set WeSpeaker's `aug_prob: 0` and
use `espnet_aug` instead. With `--checkpoint .../model_0.pt` WeSpeaker starts at epoch 1 and its
checkpoint loader keeps the first 5 994 rows of the 17 982-row SphereFace2 weight, which are the
speakers at speed 1.0 (WeSpeaker numbers speed 0.9 / 1.1 copies as label + 5 994 / + 11 988, the
same order as ESPnet's sorted `sp0.9-` / `sp1.1-` ids). An ESPnet pretraining checkpoint can be
used as the LMFT start after `python -m c2dst.wespeaker.convert_espnet --checkpoint
<exp>/latest.pth --config conf/c2dst_lmft.yaml --output exp/C2DST-LM/models/model_0.pt
--num_class 5994`, which keeps the first 5 994 rows of the head. Without `--num_class` the
converter drops the head. The LMFT start needs it: `--checkpoint` with a file without the head
stops with an error, and so does any file that lacks a tensor of the model or has one that the
model does not have (other than a head).

Extraction is WeSpeaker's `extract.py` with the same check of `--model_path`, for which a head
may be in the file or not (`c2dst.wespeaker.extract`). For the paper's scoring (cohort, AS-Norm,
QMF) see [`code.md`](code.md#wespeaker-master); the stock `local/score.sh` gives other numbers.

With a different GPU count keep `batch_size` (per GPU) at 32 / 16 and `batch_size × GPUs ×
accum_grad` at 1 536 / 384. WeSpeaker sets the epoch length itself (`sample_num_per_epoch: 0`):
`utterances (× 3 with speed perturbation) // GPUs // batch_size` mini-batches per GPU, one pass,
which is 25 593 on 4 GPUs × 32 (pretraining) and 17 062 on 4 GPUs × 16 (LMFT), the
`num_iters_per_epoch` of the ESPnet configs. The last incomplete batch is left out: 123
utterances per epoch in pretraining and 41 in LMFT with these settings. A positive
`dataset_args.sample_num_per_epoch` (0 in the configs) sets the number of samples per epoch
instead. `first_cycle_steps` and `warmup_steps`
count optimizer updates and stay as in ESPnet. The runs end 5 and 1 updates before the end of the
cycle: 25 593 × 20 // 12 = 42 655 of 42 660 updates and 17 062 × 2 // 6 = 5 687 of 5 688, when no
update is skipped. ESPnet, which restarts the accumulation count every epoch, makes 42 640 and
5 686.

## Extra config keys

Read by `c2dst.wespeaker.train`; stock `wespeaker/bin/train.py` ignores them.

| Key | Meaning |
|---|---|
| `accum_grad` | mini-batches per optimizer update (default 1) |
| `grad_clip` | L2 clipping threshold on the unscaled gradients (default 9999, as ESPnet) |
| `enable_amp` + `amp_dtype` | `auto`: bfloat16 autocast if the GPUs of all ranks have native bf16, float16 autocast with GradScaler on all ranks otherwise; `bfloat16` / `float16` force one. On GPUs older than sm80, `bfloat16` needs Triton 3.3.1 or newer; with an older one the first forward pass stops with a Triton compile error. `enable_amp: false` trains in float32 |
| `dataset_args.chunk_samples` | crop length in samples (48 000 / 96 000). WeSpeaker derives the crop from `num_frms`, which gives 47 920 or 48 080 samples for a 25 ms window, not 48 000 |
| `dataset_args.espnet_aug` | ESPnet's `rir_scp`, `rir_apply_prob`, `noise_apply_prob`, `noise_info`; with an apply probability > 0 the lists must exist and be non-empty (checked when the data pipeline is built) |

Optimizer `C2DSTAdamW` and scheduler `CosineAnnealingWarmupRestartsFix` are registered by
`c2dst.wespeaker.register()`.

## What matches ESPnet

- Model: frontend, encoder, pooling, projector and SphereFace2 (C-type margin, scale 32, t 3,
  λ 0.7, margin 0.2 / 0.3) compute the same function. With the same seed the initial weights are
  identical: WeSpeaker builds the frontend, the speaker model and the projection in the order in
  which ESPnet builds frontend, encoder, pooling, projector and loss, and nothing in between draws
  from the torch RNG.
- Optimizer: AdamW (lr from the scheduler, weight decay 0.05) with ESPnet's `exclude_weight_decay`
  rule (no decay on biases, normalisation layers, relative position biases, LayerScale, stage
  aggregation weights and the SphereFace2 bias): the same split, 129 parameter tensors with decay and 299 without.
- LR schedule: `cosineannealingwarmuprestartsfix` with the ESPnet arguments, one step per optimizer
  update; update k runs at the LR ESPnet uses for update k.
- Update rule: loss / accum_grad before backward, `clip_grad_norm_(9999)` after unscaling, a
  non-finite norm skips the update and the LR step, GradScaler only with float16. DDP
  synchronises gradients on the last mini-batch of each update (`no_sync` before it); ESPnet
  synchronises every mini-batch, with the same result.
- Global batch 1 536 / 384; 32 utterances per GPU for pretraining (128 global over 4 GPUs) and 16
  for LMFT (64 over 4 GPUs), the BatchNorm batches of the paper runs; 20 / 2 epochs of one pass
  each.
- Crops: one random 3.0 s / 6.0 s crop per utterance, shorter utterances repeated.
- Augmentation (pretraining): ESPnet's procedure. RIR with probability 0.5, then independently
  additive noise with probability 0.5 from one MUSAN category drawn with equal weight (speech: 4–7
  files at 13–20 dB SNR, noise: 1 file at 0–15 dB, music: 1 file at 5–15 dB), no renormalisation.
- Speed perturbation: each epoch draws from the 0.9 / 1.0 / 1.1 copies of every utterance (17 982
  classes), without the last incomplete batch.
- Large-margin fine-tuning: margin 0.3, 6 s crops, no augmentation, initialised from the final
  pretraining weights; only the first 5 994 SphereFace2 rows are trained, as with ESPnet's `jt`.

## What differs

- Data order. ESPnet draws one random permutation of all (pre-computed, speed-perturbed)
  utterances per epoch. WeSpeaker shuffles the utterance list per epoch, then shuffles within a
  2 500-sample buffer; with `speed_perturb_mode: expanded` the three speed copies of an utterance
  enter that buffer together.
- Speed perturbation. ESPnet's training set was made with sox `speed`; WeSpeaker computes it on the
  fly through `c2dst.wespeaker.compat`, which replaces the `torchaudio.sox_effects` call removed in
  torchaudio 2.9 with `torchaudio.functional.resample` (same length and pitch change, different
  resampling filter).
- Random numbers. The augmentation draws (RIR file, noise files, SNRs, offsets) and crop offsets
  come from different generators, so the two frameworks see different crops and noises.
- Epoch boundary. ESPnet restarts the accumulation count every epoch: the 9 mini-batches left at
  the end of a pretraining epoch (25 593 = 2 132 × 12 + 9) add their gradients to the first update
  of the next epoch. WeSpeaker counts mini-batches across epochs, so an update can span two epochs.
- LMFT head. ESPnet keeps all 17 982 rows and gives the unused ones zero gradient (they still
  receive weight decay); WeSpeaker drops them. Embeddings do not depend on these rows.
- Checkpoints. WeSpeaker's `model_<epoch>.pt` holds only the weights. Resuming with `--checkpoint`
  restarts AdamW moments and the GradScaler and drops gradients of an unfinished update; the
  first update after the resume accumulates a full `accum_grad` window. `c2dst.wespeaker.train`
  writes `model_<epoch>.c2dst.json` next to each checkpoint (successful updates, mini-batches
  consumed per GPU, mini-batches of the unfinished update), and a resume from that checkpoint
  takes the LR position from it, also when `accum_grad` has changed (the log then gives both
  values).
  Without that file the position is recomputed from the epoch number as if every earlier update
  had been done (with a warning in the log).
  ESPnet's `checkpoint.pth` restores the optimizer and scheduler.
- Non-finite gradient norm. Both skip the LR step. `c2dst.wespeaker.executor` also skips the
  optimizer step and only updates the GradScaler. ESPnet's trainer calls
  `scaler.step(optimizer)`, which skips AdamW when a gradient is inf / NaN but steps it when every
  gradient is finite and only the total norm overflowed, which is rare.
- No validation during training (ESPnet scores VoxCeleb1-O every epoch; the paper uses the final
  epoch either way).

## Verification

Checks on CPU, in the `spk_latest:202612` image:

- ESPnet `SpeakerTask.build_model` and the WeSpeaker model built with seed 0: all 482 tensors equal;
  on one batch of two 3 s waveforms the SphereFace2 loss is equal (23.474976 in eval mode,
  21.909546 in train mode with the same drop-path draws) and the gradients differ by
  ‖Δg‖/‖g‖ = 1.2e-7 / 7.4e-6.
- LR: 128 480 updates (two full cycles of the pretraining schedule, 42 660 + 85 320, and 500
  updates of the third) against
  `c2dst.espnet.scheduler` stepped as ESPnet's trainer steps it: maximum difference 0.
- Accumulation: the launcher's update loop (2 processes, DDP over gloo, accum_grad 3, updates
  crossing an epoch boundary, clipping active and inactive) against a single-process reference that
  averages the same mini-batches: parameters equal to 2e-8 (float32 input against a float64
  reference), same number of updates and LR.
- Data pipeline: 48 000-sample crops, speaker indices equal to ESPnet's `spk2utt` order, 154 of 200
  augmented crops changed (expected 150), speed copies 1/0.9 and 1/1.1 as long with labels
  + 5 994 / + 11 988.

Partial training runs on one TITAN RTX, compared with ESPnet runs of the same length on the
same GPU (ESPnet: `c2dst.espnet` on ESPnet v.202612.post1). All runs below were made before the
RoPE helpers were rewritten; that changes loss and gradients by rounding only
([`code.md`](code.md#verification)). Data order, crops and augmentation
draws differ between the two (see above), so the curves are not expected to coincide.

Pretraining, 3 000 mini-batches of 16 × accum_grad 4, float32, seed 0, the pretraining LR
schedule, a 71 928-utterance subset of the speed-perturbed set (17 982 speakers; WeSpeaker's own
speed perturbation off because the subset already holds the copies), MUSAN + RIR augmentation on
both sides. Means of the 50-mini-batch log lines in each block:

| mini-batches | loss ESPnet | loss WeSpeaker | grad_norm ESPnet | grad_norm WeSpeaker |
|---|---|---|---|---|
| 1–500 | 21.195 | 21.196 | 31.84 | 32.50 |
| 501–1000 | 21.099 | 21.068 | 19.58 | 20.65 |
| 1001–1500 | 20.777 | 20.692 | 16.36 | 16.54 |
| 1501–2000 | 20.190 | 20.026 | 14.69 | 14.88 |
| 2001–2500 | 19.536 | 19.455 | 13.27 | 13.31 |
| 2501–3000 | 18.878 | 18.782 | 11.97 | 12.01 |

The LR of all 60 log lines matches (ESPnet prints values ≥ 1e-3 rounded to three decimals).
Validation EER on the same 300 VoxCeleb1-O trials, scored as ESPnet's validation does (five 3 s
crops per utterance): ESPnet 20.67 %, WeSpeaker 22.00 %. The 300-trial EER moves in steps of about
0.7 % per trial; an ESPnet 202402-tree run of the same setting gave 24.67 %.

LMFT start: the ESPnet pretraining checkpoint (`latest.pth`, 17 982-row head) converted with
`convert_espnet` and loaded through `--checkpoint model_0.pt` (WeSpeaker kept the first 5 994 rows),
VoxCeleb2 dev, 16 × accum_grad 24, float16 autocast with GradScaler, LMFT schedule. Mini-batches
1–400: loss 1.849 (ESPnet 1.894), grad_norm 1.628 (1.632), mean LR 4.511e-6 (4.511e-6), loss
scale 65 536 in both.

Memory: the runs above used the unfused neighborhood-attention path. With it, this LMFT setting
(16 × 6 s per GPU, float16) ran out of memory on the 24 GB TITAN RTX and needed
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (about 23.5 GB in nvidia-smi). With the fused
kernel (the default on CUDA), 100 mini-batches of the same setting peaked at 20.4 GB without that
variable, at 0.89 s per mini-batch; loss 2.032 / 1.906 over mini-batches 1–50 / 51–100. These
100 mini-batches ran before one term of the fused backward changed from the output rounded to
float16 to float32.
Pretraining at 16 × 3 s in float32 fits either way.

Not run: full pretraining or LMFT, multi-GPU training (DDP was checked only on CPU over gloo),
bfloat16 training, scoring of a
WeSpeaker-trained model on the full test lists.
