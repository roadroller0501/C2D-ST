"""Speaker embeddings and cosine scores with plain PyTorch (CPU or GPU).

    python -m c2dst.infer --ckpt c2dst_lmft.pth enroll.wav test.wav
    python -m c2dst.infer --ckpt c2dst_lmft.pth --output emb.npz a.wav b.flac c.wav

Each file is read whole (no cropping), mixed down to mono and resampled to
16 kHz if needed, and embedded in one forward pass.  With exactly two files
the cosine similarity is printed; any other number needs --output.  No Triton or CUDA is needed: on CPU the
neighborhood attention runs as plain PyTorch.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from c2dst.model import load_model

SAMPLE_RATE = 16000


def load_audio(path: str) -> torch.Tensor:
    """Audio file -> (1, samples) float32 mono waveform at 16 kHz."""
    import soundfile

    wav, sr = soundfile.read(path, dtype="float32", always_2d=True)  # (samples, ch)
    wav = torch.from_numpy(wav.mean(axis=1))[None]
    if sr != SAMPLE_RATE:
        import torchaudio.functional as AF

        wav = AF.resample(wav, orig_freq=sr, new_freq=SAMPLE_RATE)
    return wav


@torch.no_grad()
def embed(model, wav: torch.Tensor) -> torch.Tensor:
    """(1, samples) waveform -> (192,) raw (not L2-normalised) embedding."""
    device = next(model.parameters()).device
    return model(wav.to(device)).float().cpu()[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("wavs", nargs="+", help="audio files (any format soundfile reads)")
    p.add_argument("--ckpt", required=True, help="model weights (.pth state_dict)")
    p.add_argument("--config", default=None,
                   help="config YAML with the model keys (default: released LMFT model)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default=None, help="save embeddings to this .npz")
    a = p.parse_args(argv)
    if not a.output and len(a.wavs) != 2:
        p.error(f"{len(a.wavs)} audio file(s) without --output: give two files (their cosine "
                "similarity is printed) or --output <file>.npz")

    model = load_model(a.ckpt, a.config, a.device)
    embs = {w: embed(model, load_audio(w)) for w in a.wavs}
    if a.output:
        # np.savez adds the suffix itself; the message names the file it writes
        out = a.output if a.output.endswith(".npz") else a.output + ".npz"
        np.savez(out, **{w: e.numpy() for w, e in embs.items()})
        print(f"wrote {len(embs)} embeddings to {out}")
    if len(a.wavs) == 2:
        e1, e2 = (embs[w] for w in a.wavs)
        print(f"{F.cosine_similarity(e1, e2, dim=0).item():.4f}")


if __name__ == "__main__":
    main()
