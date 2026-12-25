"""torchaudio >= 2.9 compatibility for WeSpeaker's data pipeline.

torchaudio 2.9 removed ``torchaudio.sox_effects``; WeSpeaker's on-the-fly speed
perturbation (dataset/processor.py) still calls
``torchaudio.sox_effects.apply_effects_tensor(wav, sr, [['speed', s], ['rate', sr]])``.
sox ``speed s`` + ``rate sr`` = reinterpret the signal at sr*s and resample to sr
(pitch and tempo change together, length / s), which is what this shim does.
"""
import sys
import types


def _apply_effects_tensor(tensor, sample_rate, effects, channels_first=True):
    import torchaudio.functional as AF

    sr = int(sample_rate)
    wav = tensor if channels_first else tensor.transpose(0, 1)
    speed = 1.0
    for eff in effects:
        name = eff[0]
        if name == "speed":
            speed *= float(eff[1])
        elif name == "rate":
            if int(float(eff[1])) != int(sample_rate):
                raise NotImplementedError("rate != input sample rate")
        else:
            raise NotImplementedError(f"sox effect {name!r} (shim supports speed, rate)")
    if speed != 1.0:
        wav = AF.resample(wav, orig_freq=int(round(sr * speed)), new_freq=sr)
    return (wav if channels_first else wav.transpose(0, 1)), sr


def install():
    import torchaudio

    if hasattr(torchaudio, "sox_effects"):
        return
    mod = types.ModuleType("torchaudio.sox_effects")
    mod.apply_effects_tensor = _apply_effects_tensor
    mod.__doc__ = __doc__
    torchaudio.sox_effects = mod
    sys.modules["torchaudio.sox_effects"] = mod
