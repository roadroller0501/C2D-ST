"""One epoch of c2dst.espnet.spk_train on synthetic audio (CPU): the random iterator,
spkfull with augmentation, SphereFace2 and the scheduler of the pretraining conf, with fewer
1D blocks.  Needs ESPnet."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("espnet2")
soundfile = pytest.importorskip("soundfile")

from c2dst import C2DST  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEAKERS, UTTS, BATCH, UPDATES = 3, 2, 2, 3
SCHEDULE = dict(first_cycle_steps=20, max_lr=0.008, min_lr=0.0008, warmup_steps=8)


def _write_data(d):
    """wav.scp, utt2spk, spk2utt, category2utt, two trials and lists of one noise and one RIR."""
    rng = np.random.default_rng(0)

    def wav(name, samples):
        soundfile.write(d / f"{name}.wav", 0.1 * rng.standard_normal(samples), 16000)
        return f"{name} {d}/{name}.wav\n"

    utts = [(f"s{s}", f"s{s}-u{u}") for s in range(SPEAKERS) for u in range(UTTS)]
    (d / "wav.scp").write_text("".join(wav(u, 12000) for _, u in utts))
    (d / "utt2spk").write_text("".join(f"{u} {s}\n" for s, u in utts))
    spk2utt = "".join(f"s{s} " + " ".join(u for t, u in utts if t == f"s{s}") + "\n"
                      for s in range(SPEAKERS))
    (d / "spk2utt").write_text(spk2utt)
    (d / "category2utt").write_text(spk2utt)
    trials = [("s0-u0", "s0-u1", 1), ("s0-u0", "s1-u0", 0)]
    (d / "trial.scp").write_text("".join(f"{a}*{b} {d}/{a}.wav\n" for a, b, _ in trials))
    (d / "trial2.scp").write_text("".join(f"{a}*{b} {d}/{b}.wav\n" for a, b, _ in trials))
    (d / "trial_label").write_text("".join(f"{a}*{b} {y}\n" for a, b, y in trials))
    (d / "train_shape").write_text("".join(f"{u} 12000\n" for _, u in utts))
    (d / "valid_shape").write_text("".join(f"{a}*{b} 12000\n" for a, b, _ in trials))
    (d / "noise.scp").write_text(wav("noise", 20000))
    (d / "rir.scp").write_text(wav("rir", 800))


def _write_conf(d):
    with open(os.path.join(ROOT, "recipes/espnet/conf/c2dst_pretrain.yaml")) as f:
        conf = yaml.safe_load(f)
    conf["encoder_conf"]["num_blocks_1d"] = 1
    conf["preprocessor_conf"].update(
        target_duration=0.5, num_eval=1, rir_apply_prob=1.0, rir_scp=str(d / "rir.scp"),
        noise_apply_prob=1.0, noise_info=[[1.0, str(d / "noise.scp"), [1, 1], [0, 15]]])
    conf["scheduler_conf"].update(SCHEDULE)
    conf.update(max_epoch=1, batch_size=BATCH, accum_grad=1, num_iters_per_epoch=UPDATES,
                valid_batch_size=2, num_workers=0, use_amp=False)
    (d / "conf.yaml").write_text(yaml.safe_dump(conf))


def test_one_epoch(tmp_path):
    _write_data(tmp_path)
    _write_conf(tmp_path)
    d, exp = tmp_path, tmp_path / "exp"
    out = subprocess.run(
        [sys.executable, "-m", "c2dst.espnet.spk_train", "--config", f"{d}/conf.yaml",
         "--use_preprocessor", "true", "--ngpu", "0", "--output_dir", str(exp),
         "--train_data_path_and_name_and_type", f"{d}/wav.scp,speech,sound",
         "--train_data_path_and_name_and_type", f"{d}/utt2spk,spk_labels,text",
         "--train_shape_file", f"{d}/train_shape",
         "--valid_data_path_and_name_and_type", f"{d}/trial.scp,speech,sound",
         "--valid_data_path_and_name_and_type", f"{d}/trial2.scp,speech2,sound",
         "--valid_data_path_and_name_and_type", f"{d}/trial_label,spk_labels,text",
         "--valid_shape_file", f"{d}/valid_shape", "--fold_length", "120000",
         "--spk2utt", f"{d}/spk2utt", "--spk_num", str(SPEAKERS)],
        capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert out.returncode == 0, out.stderr[-3000:]

    # the weights load strictly with the config.yaml of the run, head included
    model = C2DST.from_pretrained(exp / "latest.pth", exp / "config.yaml", with_loss=True)
    assert model.loss.weight.shape == (SPEAKERS, 192)
    state = torch.load(exp / "checkpoint.pth", weights_only=True)
    optimizer, = state["optimizers"]
    assert {int(s["step"]) for s in optimizer["state"].values()} == {UPDATES}

    # linear warm-up: min_lr + (max_lr - min_lr) * k / warmup_steps after update k
    lo, hi, warmup = (SCHEDULE[k] for k in ("min_lr", "max_lr", "warmup_steps"))
    lrs = [lo + (hi - lo) * k / warmup for k in range(1, UPDATES + 1)]
    groups = optimizer["param_groups"]
    assert sorted(g["weight_decay"] for g in groups) == [0.0, 0.05]
    stats = state["reporter"]["stats"][1]["train"]
    for i, group in enumerate(groups):
        assert group["lr"] == pytest.approx(lrs[-1], rel=1e-9)
        assert stats[f"optim0_lr{i}"] == pytest.approx(sum(lrs) / UPDATES, rel=1e-6)
    assert np.isfinite(stats["loss"]) and stats["loss"] > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
