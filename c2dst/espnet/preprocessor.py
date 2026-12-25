# Adapted from ESPnet (Apache 2.0): espnet2/train/preprocessor.py SpkPreprocessor,
# as modified in the ESPnet 202402 tree the paper was trained with.
"""Preprocessor ``spkfull``.

Differences from ESPnet's ``spk`` preprocessor:
  * training: one random ``target_duration`` crop, short utterances wrapped
  * evaluation: ``target_duration < 0`` means the whole utterance (up to
    -target_duration samples per crop), so full-length embeddings come out of
    the same pipeline; a validation set may be a plain utterance list (no
    ``speech2``)
  * speaker labels are optional at evaluation (wav.scp-only extraction)
"""
import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.signal
import soundfile
from typeguard import typechecked

from espnet2.train.preprocessor import CommonPreprocessor


def _eval_crops(audio: np.ndarray, duration: int, num_eval: int) -> np.ndarray:
    """(samples,) -> (num_eval, duration) evenly spaced crops; duration < 0: the
    whole utterance as one crop if it is shorter than -duration samples."""
    if duration < 0:
        duration = -duration
        if len(audio) < duration:
            return np.expand_dims(audio, axis=0)
    elif len(audio) < duration:
        audio = np.pad(audio, (0, duration - len(audio) + 1), "wrap")
    starts = np.linspace(0, len(audio) - duration, num=num_eval)
    return np.stack([audio[int(s): int(s) + duration] for s in starts], axis=0)


class SpkPreprocessorFull(CommonPreprocessor):
    """Args:
        train: training mode
        target_duration: crop length in seconds (negative at evaluation: whole utterance)
        spk2utt: training spk2utt (defines the label index of each speaker)
        sample_rate: sampling rate
        num_eval: number of evaluation crops per utterance
        rir_scp / rir_apply_prob: reverberation augmentation
        noise_info: [(prob, noise_scp, (min_num, max_num), (min_db, max_db)), ...]
        noise_apply_prob: probability of additive noise

    Augmentation lists are read only with ``train=True``.  There, an apply
    probability > 0 needs a non-empty list (rir_scp; noise_info with at least
    one entry of weight > 0, each list non-empty): ValueError otherwise.
    """

    def __init__(
        self,
        train: bool,
        target_duration: float,
        spk2utt: Optional[str] = None,
        sample_rate: int = 16000,
        num_eval: int = 10,
        rir_scp: Optional[str] = None,
        rir_apply_prob: float = 1.0,
        noise_info: List[Tuple[float, str, Tuple[int, int], Tuple[float, float]]] = None,
        noise_apply_prob: float = 1.0,
    ):
        super().__init__(train, rir_scp=rir_scp, rir_apply_prob=rir_apply_prob)
        self.spk2label = None
        self.sample_rate = sample_rate
        self.target_duration = int(target_duration * sample_rate)
        self.num_eval = num_eval
        if train:
            with open(spk2utt, "r") as f_s2u:
                self.spk2label = {
                    line.strip().split(" ")[0]: i for i, line in enumerate(f_s2u)
                }
            self.nspk = len(self.spk2label)
        self.rir_scp = rir_scp
        if train and rir_apply_prob > 0 and not self.rirs:
            raise ValueError(f"rir_apply_prob={rir_apply_prob} needs a non-empty rir_scp, "
                             f"got {rir_scp!r}")

        self.noise_apply_prob = noise_apply_prob
        self.noises = []
        self.noise_probs = []
        self.noise_db_ranges = []
        self.noise_num_to_mix = []
        if train and noise_apply_prob > 0:  # evaluation never adds noise
            for prob, noise_scp, num_to_mix, db_range in noise_info or ():
                if prob > 0:
                    assert len(db_range) == 2 and db_range[0] <= db_range[1], db_range
                    assert len(num_to_mix) == 2 and num_to_mix[0] <= num_to_mix[1], num_to_mix
                    self.noise_probs.append(prob)
                    self.noise_db_ranges.append(tuple(db_range))
                    self.noise_num_to_mix.append(num_to_mix)
                    with open(noise_scp, "r", encoding="utf-8") as f:
                        noises = [line.strip().split(None, 1)[-1] for line in f]
                    if not noises:
                        raise ValueError(f"noise list {noise_scp} is empty")
                    self.noises.append(noises)
            if not self.noises:
                raise ValueError(f"noise_apply_prob={noise_apply_prob} needs noise_info "
                                 "with at least one entry of weight > 0")

    def __repr__(self):
        name = self.__class__.__module__ + "." + self.__class__.__name__
        msg = f"{name}(train={self.train}"
        if self.spk2label:
            msg += f", len(spk2label)={len(self.spk2label)}"
        msg += f", target_duration={self.target_duration}, num_eval={self.num_eval}"
        if self.rirs is not None and self.rir_apply_prob > 0:
            msg += f", rir_scp={self.rir_scp}, rir_apply_prob={self.rir_apply_prob}"
        if self.noise_apply_prob > 0 and self.noises:
            msg += (f", noise_apply_prob={self.noise_apply_prob}"
                    f", noises.shapes={[len(n) for n in self.noises]}"
                    f", noise_probs={self.noise_probs}"
                    f", noise_db_ranges={self.noise_db_ranges}"
                    f", noise_num_to_mix={self.noise_num_to_mix}")
        return msg + ")"

    def _speech_process(self, data: Dict[str, np.ndarray]):
        if self.train:
            audio = data["speech"]
            if len(audio) < self.target_duration:
                # repeat a short utterance up to the crop length
                audio = np.pad(audio, (0, self.target_duration - len(audio)), "wrap")
                data["speech"] = audio[: self.target_duration]
            else:
                start = int(np.int64(random.random() * (len(audio) - self.target_duration)))
                data["speech"] = audio[start: start + self.target_duration]
            if self.noise_apply_prob > 0 or self.rir_apply_prob > 0:
                data["speech"] = self._apply_data_augmentation(data["speech"])
        else:
            data["speech"] = _eval_crops(data["speech"], self.target_duration, self.num_eval)
            if "speech2" in data:
                data["speech2"] = _eval_crops(
                    data["speech2"], self.target_duration, self.num_eval
                )
        return data

    def _convolve_rir(self, speech, rirs):
        rir_path = np.random.choice(rirs)
        rir = None
        if rir_path is not None:
            rir, _ = soundfile.read(rir_path, dtype=np.float64, always_2d=True)
            rir = rir.T  # (Nmic, Time)
            rir = rir / np.sqrt(np.sum(rir ** 2))
            speech = scipy.signal.convolve(speech, rir, mode="full")[:, : speech.shape[1]]
        return speech, rir

    def _load_noise(self, speech, speech_db, noises, noise_db_low, noise_db_high):
        nsamples = speech.shape[1]
        noise_path = np.random.choice(noises)
        noise = None
        if noise_path is not None:
            noise_snr = np.random.uniform(noise_db_low, noise_db_high)
            with soundfile.SoundFile(noise_path) as f:
                if f.frames == nsamples:
                    noise = f.read(dtype=np.float64)
                elif f.frames < nsamples:
                    noise = np.pad(f.read(dtype=np.float64), (0, nsamples - f.frames),
                                   mode="wrap")
                else:
                    f.seek(np.random.randint(0, f.frames - nsamples))
                    noise = f.read(nsamples, dtype=np.float64)
                    if len(noise) != nsamples:
                        raise RuntimeError(f"Something wrong: {noise_path}")
            noise = noise[None, :]  # (Nmic, Time)
            noise_db = 10 * np.log10(np.mean(noise ** 2) + 1e-4)
            noise = noise * np.sqrt(10 ** ((speech_db - noise_db - noise_snr) / 10))
        return noise

    def _apply_data_augmentation(self, speech):
        speech = speech[None, :] if speech.ndim == 1 else speech.T  # (Nmic, Time)

        if self.rirs is not None and self.rir_apply_prob >= np.random.random():
            speech, _ = self._convolve_rir(speech, self.rirs)

        if self.noises and self.noise_apply_prob >= np.random.random():
            idx = random.choices(range(len(self.noises)), weights=self.noise_probs, k=1)[0]
            low, high = self.noise_num_to_mix[idx]
            num_to_mix = low if low == high else np.random.randint(low, high + 1)
            speech_db = 10 * np.log10(np.mean(speech ** 2) + 1e-4)
            noiselist = [
                self._load_noise(speech, speech_db, self.noises[idx],
                                 self.noise_db_ranges[idx][0], self.noise_db_ranges[idx][1])
                for _ in range(num_to_mix)
            ]
            noise = np.sum(np.concatenate(noiselist, axis=0), axis=0, keepdims=True)
            speech = speech + noise
        return np.squeeze(speech, axis=0)

    def _text_process(self, data: Dict[str, Union[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """Speaker labels -> integers (training: index in spk2utt)."""
        if "spk_labels" in data:
            if self.train:
                data["spk_labels"] = np.asarray([self.spk2label[data["spk_labels"]]],
                                                dtype=np.int64)
            else:
                data["spk_labels"] = np.asarray([int(data["spk_labels"])])
        if "task_tokens" in data:
            data["task_tokens"] = np.asarray([int(data["task_tokens"])])
        return data

    @typechecked
    def __call__(self, uid: str, data: Dict[str, Union[str, np.ndarray]]
                 ) -> Dict[str, np.ndarray]:
        data = self._text_process(data)
        data = self._speech_process(data)
        return data
