# Third-party notices

## ReDimNet

The stage-aggregation modules in `c2dst/nn/layers.py` (`reorder`, `to1d`, `weight1d`,
`weight2d`) are adapted from ReDimNet (<https://github.com/IDRnD/redimnet>,
`redimnet/layers/redim_structural.py`), which is under the MIT License:

```
MIT License

Copyright (c) 2024 ID R&D, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NATTEN

`c2dst/nn/natten_triton.py` re-implements the unfused neighborhood-attention ops of NATTEN 0.17
(<https://github.com/SHI-Labs/NATTEN>) with the same semantics, and `c2dst/nn/na_fused.py`
computes the same attention. NATTEN is under the MIT License:

```
MIT License

Copyright (c) 2022 - 2024 Ali Hassani.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## timm

`DropPath` in `c2dst/nn/layers.py` is adapted from timm
(<https://github.com/huggingface/pytorch-image-models>, `timm/layers/drop.py`), Copyright 2020
Ross Wightman, under the Apache License 2.0 (the license of this repository, [LICENSE](LICENSE)).

## pytorch-cosine-annealing-with-warmup

`c2dst/espnet/scheduler.py` is adapted from
<https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup> (through ESPnet's
`espnet2/schedulers/cosine_anneal_warmup_restart.py`), and `c2dst/wespeaker/scheduler.py`
computes the same schedule. That code is under the MIT License:

```
MIT License

Copyright (c) 2022 Naoki Katsura

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ESPnet and WeSpeaker (Apache License 2.0)

These files are adapted from ESPnet (<https://github.com/espnet/espnet>; most of them as modified
in the in-house ESPnet 202402 tree the paper was trained with) or WeSpeaker
(<https://github.com/wenet-e2e/wespeaker>), both under the Apache License 2.0 (the license of
this repository, [LICENSE](LICENSE)). Each file's header names its source.

| File | Source |
|---|---|
| `c2dst/espnet/preprocessor.py` | ESPnet `espnet2/train/preprocessor.py` (`SpkPreprocessor`) |
| `c2dst/espnet/extract_embed.py` | ESPnet `espnet2/train/spk_trainer.py` (`SpkTrainer.extract_embed`) |
| `c2dst/espnet/random_iterator.py` | ESPnet 202402 tree: random sampler and iterator factory |
| `c2dst/espnet/scheduler.py` | ESPnet `espnet2/schedulers/cosine_anneal_warmup_restart.py` (itself from the MIT-licensed code above) |
| `c2dst/nn/frontend.py` | ESPnet `espnet2/asr/frontend/melspec_torch.py` (2023, Jee-weon Jung) |
| `c2dst/nn/pooling.py` | ESPnet `espnet2/spk/pooling/chn_attn_stat_pooling.py`, `espnet2/spk/projector/rawnet3_projector.py` |
| `c2dst/nn/loss.py` | WeSpeaker `wespeaker/models/projections.py` (SphereFace2) |
| `c2dst/wespeaker/executor.py` | WeSpeaker `wespeaker/utils/executor.py` (skeleton of `run_epoch`; 2021 Hongji Wang, 2022 Chengdong Liang) |
| `recipes/espnet/local/calculate_eer_mindcf.py`, `generate_cohort_list.py`, `generate_qmf_train_list.py`, `spk_apply_qmf_func.py`, `spk_apply_score_norm.py`, `spk_calculate_scores_from_embeddings.py` | ESPnet `egs2/TEMPLATE/spk1/pyscripts/utils/` (same names) |

## VoxCeleb2 metadata

The paper's cohort and QMF list files (`cohort_speech_shape`, `qmf_train_speech_shape`,
`qmf_train_label`, published with the weights on Hugging Face, not part of this
repository) hold VoxCeleb2 utterance ids, sample counts and trial labels derived from them. The
VoxCeleb2 metadata is licensed under the Creative Commons Attribution 4.0 International License
(CC BY 4.0) by its authors (J. S. Chung, A. Nagrani, A. Zisserman, "VoxCeleb2: Deep Speaker
Recognition", Interspeech 2018). These files are not covered by the Apache License of this
repository.
