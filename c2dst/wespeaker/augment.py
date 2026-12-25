"""ESPnet ``spkfull`` training crop and augmentation as WeSpeaker pipeline stages.

``dataset_args`` keys read by c2dst.wespeaker.train (stock WeSpeaker ignores them):

    chunk_samples: 48000        # crop length in samples (replaces the num_frms-derived
                                # length, which cannot be 48000 with a 25 ms window)
    espnet_aug:                 # the preprocessor_conf augmentation keys of the ESPnet config
      rir_scp: rirs.scp         # one RIR path per line (or "<id> <path>")
      rir_apply_prob: 0.5
      noise_apply_prob: 0.5
      noise_info:               # [weight, noise scp, [min_num, max_num], [min_snr, max_snr]]
      - [1.0, musan_speech.scp, [4, 7], [13, 20]]
      - [1.0, musan_noise.scp, [1, 1], [0, 15]]
      - [1.0, musan_music.scp, [1, 1], [5, 15]]

The stage reproduces SpkPreprocessorFull._apply_data_augmentation
(c2dst/espnet/preprocessor.py): RIR with probability rir_apply_prob, then,
independently, additive noise with probability noise_apply_prob from one
category drawn by weight, num_to_mix files summed, each at an SNR drawn from
its range against the (reverberated) speech power; no renormalisation.  Set
WeSpeaker's own ``aug_prob: 0`` (or leave reverb_data / noise_data unset) when
using it.
"""
import functools
import random

import numpy as np
import scipy.signal
import soundfile
import torch


def _read_scp(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip().split(None, 1)[-1] for line in f if line.strip()]


def _read_nonempty_scp(path, what):
    if not path:
        raise ValueError(f"{what}: no list given")
    items = _read_scp(path)
    if not items:
        raise ValueError(f"{what}: {path} lists no files")
    return items


class EspnetAugment:
    """With an apply probability > 0 its lists must exist and be non-empty
    (checked here, not mid-training)."""

    def __init__(self, rir_scp=None, rir_apply_prob=0.0, noise_info=(),
                 noise_apply_prob=0.0):
        self.rir_apply_prob = float(rir_apply_prob)
        self.rirs = None
        if self.rir_apply_prob > 0:
            self.rirs = _read_nonempty_scp(
                rir_scp, f"espnet_aug.rir_apply_prob={self.rir_apply_prob} needs rir_scp")
        self.noise_apply_prob = float(noise_apply_prob)
        self.noises, self.noise_probs, self.noise_db_ranges, self.noise_num_to_mix = \
            [], [], [], []
        if self.noise_apply_prob > 0:
            for prob, scp, num_to_mix, db_range in noise_info or ():
                if prob > 0:
                    assert len(db_range) == 2 and db_range[0] <= db_range[1], db_range
                    assert len(num_to_mix) == 2 and num_to_mix[0] <= num_to_mix[1], num_to_mix
                    self.noise_probs.append(float(prob))
                    self.noise_db_ranges.append(tuple(db_range))
                    self.noise_num_to_mix.append(tuple(num_to_mix))
                    self.noises.append(_read_nonempty_scp(scp, "espnet_aug.noise_info"))
            if not self.noises:
                raise ValueError(f"espnet_aug.noise_apply_prob={self.noise_apply_prob} needs "
                                 "noise_info with at least one entry of weight > 0")

    @property
    def active(self):
        return bool(self.rirs) or bool(self.noises)

    def _convolve_rir(self, speech, rng):
        rir, _ = soundfile.read(self.rirs[rng.integers(len(self.rirs))],
                                dtype=np.float64, always_2d=True)
        rir = rir.T  # (Nmic, Time)
        rir = rir / np.sqrt(np.sum(rir ** 2))
        return scipy.signal.convolve(speech, rir, mode="full")[:, : speech.shape[1]]

    def _load_noise(self, nsamples, speech_db, noises, db_low, db_high, rng):
        path = noises[rng.integers(len(noises))]
        snr = rng.uniform(db_low, db_high)
        with soundfile.SoundFile(path) as f:
            if f.frames == nsamples:
                noise = f.read(dtype=np.float64)
            elif f.frames < nsamples:
                noise = np.pad(f.read(dtype=np.float64), (0, nsamples - f.frames), mode="wrap")
            else:
                f.seek(int(rng.integers(0, f.frames - nsamples)))
                noise = f.read(nsamples, dtype=np.float64)
                if len(noise) != nsamples:
                    raise RuntimeError(f"short read: {path}")
        noise = noise[None, :]
        noise_db = 10 * np.log10(np.mean(noise ** 2) + 1e-4)
        return noise * np.sqrt(10 ** ((speech_db - noise_db - snr) / 10))

    def __call__(self, speech: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(Time,) float64 -> (Time,) float64."""
        speech = speech[None, :]
        if self.rirs and self.rir_apply_prob >= rng.random():
            speech = self._convolve_rir(speech, rng)
        if self.noises and self.noise_apply_prob >= rng.random():
            idx = random.choices(range(len(self.noises)), weights=self.noise_probs, k=1)[0]
            low, high = self.noise_num_to_mix[idx]
            num = low if low == high else int(rng.integers(low, high + 1))
            speech_db = 10 * np.log10(np.mean(speech ** 2) + 1e-4)
            noise = sum(
                self._load_noise(speech.shape[1], speech_db, self.noises[idx],
                                 *self.noise_db_ranges[idx], rng)
                for _ in range(num))
            speech = speech + noise
        return speech[0]


def espnet_augment(data, aug: EspnetAugment):
    """WeSpeaker Processor stage: sample['wav'] (1, T) float32 tensor."""
    rng = None
    for sample in data:
        if rng is None:
            # python's random is seeded per DataLoader worker (and per rank / epoch)
            rng = np.random.default_rng(random.getrandbits(64))
        wav = sample["wav"][0].numpy().astype(np.float64)
        sample["wav"] = torch.from_numpy(aug(wav, rng).astype(np.float32)).unsqueeze(0)
        yield sample


def _fixed_random_chunk(data, chunk_len, data_type="shard/raw/feat", *, orig,
                        chunk_samples):
    if data_type == "feat":
        return orig(data, chunk_len, data_type)
    return orig(data, int(chunk_samples), data_type)


def fixed_random_chunk(chunk_samples: int):
    """Stand-in for wespeaker.dataset.processor.random_chunk with a fixed length
    (a functools.partial of a module-level function, so it pickles for
    DataLoader workers started with spawn)."""
    import wespeaker.dataset.processor as processor

    return functools.partial(_fixed_random_chunk, orig=processor.random_chunk,
                             chunk_samples=int(chunk_samples))


def install_compat(data):
    """Outermost pipeline stage: installs the torchaudio >= 2.9 ``sox_effects`` shim
    (c2dst.wespeaker.compat) in the process that iterates the dataset, before any
    sample is pulled through WeSpeaker's speed perturbation.  DataLoader workers
    started with spawn import modules afresh, so the launcher's install() does not
    reach them."""
    from c2dst.wespeaker import compat

    compat.install()
    yield from data


def wrap_dataset(dataset_fn):
    """Wrap wespeaker.dataset.dataset.Dataset to honour chunk_samples / espnet_aug."""
    import wespeaker.dataset.dataset as wds
    import wespeaker.dataset.processor as processor

    def Dataset(data_type, data_list_file, configs, spk2id_dict, whole_utt=False,
                reverb_lmdb_file=None, noise_lmdb_file=None, repeat_dataset=True):
        chunk = configs.get("chunk_samples")
        aug_conf = configs.get("espnet_aug")
        if aug_conf and configs.get("aug_prob", 0.6) > 0 and reverb_lmdb_file \
                and noise_lmdb_file:
            raise ValueError("espnet_aug and WeSpeaker's reverb/noise augmentation are "
                             "both on; set dataset_args.aug_prob: 0")
        orig_chunk = processor.random_chunk
        if chunk and not whole_utt:
            processor.random_chunk = fixed_random_chunk(chunk)
        try:
            dataset = dataset_fn(data_type, data_list_file, configs, spk2id_dict,
                                 whole_utt=whole_utt, reverb_lmdb_file=reverb_lmdb_file,
                                 noise_lmdb_file=noise_lmdb_file,
                                 repeat_dataset=repeat_dataset)
        finally:
            processor.random_chunk = orig_chunk
        if aug_conf and data_type != "feat":
            if configs.get("frontend", "fbank") == "fbank":
                raise ValueError("espnet_aug needs a waveform frontend (not fbank)")
            aug = EspnetAugment(**aug_conf)
            if aug.active:
                dataset = wds.Processor(dataset, espnet_augment, aug)
        return wds.Processor(dataset, install_compat)

    return Dataset
