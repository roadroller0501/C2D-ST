"""Export C2D-ST weights to ONNX: 16 kHz waveform in, speaker embedding out.

    pip install ".[onnx]"
    python tools/export_onnx.py --ckpt weights/c2dst_lmft.pth --output c2dst_lmft.onnx

Input ``speech`` (batch, samples) float32, output ``embedding`` (batch, 192) float32; batch
and samples are free, and 192 is ``projector_conf.output_size`` of the released configs.  The
log-Mel frontend is part of the graph.  The graph has operators of the standard ONNX domain
only (opset 17).  It does not test the length of its input: with the released configs it
fails or returns NaN below 480 samples, where the PyTorch model raises ValueError; with other
frontend or stem settings the shortest input differs.  A SphereFace2 head in the file is left
out.

Before the file gets its name, onnx.checker checks it and its embeddings in ONNX Runtime
(CPU) are compared with PyTorch for two inputs, one with fewer attention frames than the RoPE
reference length ``extra_len`` and one with more: about 0.25 and 1.5 times ``extra_len`` with
the released configs.  A config for which no input has fewer is refused.  A difference above
TOLERANCE stops the export.  Both sides use the config given, so this does not show a config
that does not belong to the weights.

--output must not exist yet, and its folder must allow hard links (FAT and exFAT do not).  A
run that fails or is interrupted by Ctrl-C before the file gets its name leaves no --output.
Its temporary file (.export_onnx.*) is removed too, unless the interrupt comes right after
its creation or the removal fails.
"""
import argparse
import copy
import math
import os
import sys
import tempfile
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from c2dst.model import load_model
from c2dst.nn.attention import (
    AxialAttnStaticv1,
    GAttn1DStaticv1,
    NAttn1DDecayRpbv1,
    NAttn2DDecayRpbv1,
)
from c2dst.nn.pooling import MIN_SAMPLES

OPSET = 17
TOLERANCE = 1e-4  # largest |ONNX Runtime - PyTorch| relative to the largest |PyTorch| value
POSITIONS = 8  # frequency positions per matrix product of the attention along time


# --------------------------------------------------------------------------- #
# The frontend and the attention modules of c2dst.nn in operations that the
# exporter writes for any batch size and length.  Each takes its parameters from
# the module it stands for.  Lengths come from the shape of the module's input:
# the exporter wrote the length of the example input when they came from a tensor
# made inside the module.
# --------------------------------------------------------------------------- #
class Frontend(nn.Module):
    """MelSpectrogramTorchFix with the STFT as a convolution with the windowed DFT basis."""

    def __init__(self, src):
        super().__init__()
        spec = src.transform.spectrogram
        self.hop, self.pad, self.bins = spec.hop_length, spec.n_fft // 2, spec.n_fft // 2 + 1
        left = (spec.n_fft - spec.win_length) // 2  # torch.stft centres a shorter window
        window = F.pad(spec.window.double(), (left, spec.n_fft - spec.win_length - left))
        angle = 2 * math.pi / spec.n_fft * torch.outer(torch.arange(self.bins).double(),
                                                       torch.arange(spec.n_fft).double())
        basis = torch.cat([torch.cos(angle), torch.sin(angle)]) * window
        self.register_buffer("basis", basis.float()[:, None])  # (2 bins, 1, n_fft)
        self.register_buffer("mel", src.transform.mel_scale.fb.clone())  # (bins, n_mels)
        self.register_buffer("preemphasis", src.flipped_filter.flatten().clone())

    def forward(self, speech):
        x = torch.cat([speech[:, 1:2], speech], dim=1)  # reflect padding by one sample
        x = self.preemphasis[0] * x[:, :-1] + self.preemphasis[1] * x[:, 1:]
        x = F.pad(x[:, None], (self.pad, self.pad), "reflect")
        real, imag = F.conv1d(x, self.basis, stride=self.hop).split(self.bins, dim=1)
        x = torch.matmul((real ** 2 + imag ** 2).transpose(1, 2), self.mel)
        x = torch.log(x + 1e-6)  # (B, frames, n_mels)
        # ReduceMean loses digits on values around log(1e-6), which matters in the bands of
        # very quiet audio that hardly change; the constant drops out below
        x = x - x[:, :1]
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
        return x, None


class NeighborhoodAttention(nn.Module):
    """NAttn1DDecayRpbv1 / NAttn2DDecayRpbv1: the keys and values of every window are
    gathered by index; slots outside the grid are masked."""

    def __init__(self, src):
        super().__init__()
        self.qkv, self.proj = src.qkv, src.proj
        self.n_head, self.d_head, self.scale = src.n_head, src.d_head, src.scale
        self.kernel_size = src.kernel_size
        # rpb holds the offsets -(K - 1) .. K - 1 of each axis, a window -K//2 .. K//2
        bias = src.rpb.detach()
        for axis, k in enumerate(self.kernel_size, 1):
            bias = bias.narrow(axis, k - 1 - k // 2, k)
        self.register_buffer("bias", bias.flatten(1).unsqueeze(1).clone())  # (heads, 1, slots)
        self.register_buffer("rpe", src.rpe.detach().clone())  # (heads, slots, d_head)

    def windows(self, x):
        """Index into the flattened grid and validity of each window slot, both
        (positions, slots), for x (B, *grid, C).  A slot outside the grid on some axis is
        invalid and takes position 0 of that axis."""
        index = valid = None
        for axis, k in enumerate(self.kernel_size, 1):
            size = x.shape[axis]
            pos = torch.arange(size)[:, None] + torch.arange(k) - k // 2
            inside = (pos >= 0) & (pos < size)
            pos = pos * inside
            if index is None:
                index, valid = pos, inside
            else:
                index = index[:, None, :, None] * size + pos[None, :, None, :]
                valid = valid[:, None, :, None] & inside[None, :, None, :]
                index, valid = (t.flatten(2).flatten(0, 1) for t in (index, valid))
        return index, valid

    def forward(self, x):
        index, valid = self.windows(x)
        qkv = self.qkv(x).flatten(1, -2).unflatten(-1, (self.n_head, 3 * self.d_head))
        q, k, v = qkv.transpose(1, 2).split(self.d_head, dim=-1)  # (B, heads, positions, d_head)
        attn = torch.matmul(k[:, :, index], (q * self.scale)[..., None]).squeeze(-1) + self.bias
        attn = attn.masked_fill(~valid, torch.finfo(attn.dtype).min).softmax(-1)
        out = torch.matmul(attn[..., None, :], v[:, :, index]).squeeze(-2)
        out = out + torch.matmul(attn, self.rpe)
        return self.proj(out.transpose(1, 2).reshape(x.shape))


def rope(q, k, length, rates, ref_length=None, base=None):
    """c2dst.nn.attention.rope_qk for q, k (..., length, d_head) and rates (d_head // 2,),
    NTK-scaled when length is above ref_length."""
    pos = torch.arange(length).float()
    if ref_length is not None:
        ratio = (pos[-1] + 1) / ref_length
        log_ratio = torch.log(ratio.clamp(min=1.0)) / math.log(base)  # 0 up to ref_length
        d_head = q.shape[-1]
        scaled = rates ** (1 + (1 + 2 / (d_head - 2)) * log_ratio)
        rates = torch.where(rates >= 1, rates, scaled)
    angle = pos[:, None] * rates
    cos, sin = torch.cos(angle), torch.sin(angle)

    def rotate(x):
        even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    return rotate(q), rotate(k)


def attention(q, k, v):
    """Unmasked scaled dot-product attention on (..., length, d_head)."""
    attn = torch.matmul(q * q.shape[-1] ** -0.5, k.transpose(-2, -1)).softmax(-1)
    return torch.matmul(attn, v)


class GlobalAttention(nn.Module):
    """GAttn1DStaticv1"""

    def __init__(self, src):
        super().__init__()
        self.qkv, self.proj = src.qkv, src.proj
        self.n_head, self.d_head = src.n_head, src.d_head
        self.extra_len, self.base = src.extra_len, src.base
        self.register_buffer("rates", src.pe[0].clone())  # the same for every head

    def forward(self, x):
        qkv = self.qkv(x).unflatten(-1, (self.n_head, 3 * self.d_head)).transpose(1, 2)
        q, k, v = qkv.split(self.d_head, dim=-1)  # (B, heads, T, d_head)
        q, k = rope(q, k, x.shape[1], self.rates, self.extra_len, self.base)
        return self.proj(attention(q, k, v).transpose(1, 2).flatten(2))


class AxialAttention(nn.Module):
    """AxialAttnStaticv1"""

    def __init__(self, src):
        super().__init__()
        self.qkv, self.proj = src.qkv, src.proj
        self.n_head, self.d_head = src.n_head, src.d_head
        self.extra_len, self.base = src.extra_len, src.base
        self.register_buffer("rates_f", src.pe_1[0].clone())
        self.register_buffer("rates_t", src.pe_2[0].clone())

    def forward(self, x):  # (B, T, F, C)
        qkv = self.qkv(x).unflatten(-1, (2, self.n_head, 3 * self.d_head))
        along_f, along_t = qkv.unbind(3)  # (B, T, F, heads, 3 d_head)
        q, k, v = along_f.permute(0, 3, 1, 2, 4).split(self.d_head, dim=-1)
        q, k = rope(q, k, x.shape[2], self.rates_f)
        out_f = attention(q, k, v).permute(0, 2, 3, 1, 4)
        q, k, v = along_t.permute(0, 3, 2, 1, 4).split(self.d_head, dim=-1)
        q, k = rope(q, k, x.shape[1], self.rates_t, self.extra_len, self.base)
        # the weights take T x T values for each frequency position: a few positions at a time
        out_t = torch.cat([attention(*(t[:, :, i:i + POSITIONS] for t in (q, k, v)))
                           for i in range(0, int(x.shape[2]), POSITIONS)], dim=2)
        out_t = out_t.permute(0, 3, 2, 1, 4)
        return self.proj(torch.cat([out_f, out_t], dim=-2).flatten(-2))


REPLACEMENTS = {
    NAttn1DDecayRpbv1: NeighborhoodAttention,
    NAttn2DDecayRpbv1: NeighborhoodAttention,
    GAttn1DStaticv1: GlobalAttention,
    AxialAttnStaticv1: AxialAttention,
}


def exportable(model):
    """A copy of ``model`` with the modules above in place of its own; ``model`` and the
    classes of c2dst are left as they are."""
    model = copy.deepcopy(model).cpu().eval()
    model.frontend = Frontend(model.frontend)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) in REPLACEMENTS:
                setattr(parent, name, REPLACEMENTS[type(child)](child))
    return model


# --------------------------------------------------------------------------- #
# Export, comparison and file handling
# --------------------------------------------------------------------------- #
def noise(batch, samples):
    return 0.05 * torch.randn(batch, samples, generator=torch.Generator().manual_seed(0))


def least_samples(model, frames):
    """The shortest input that the model takes and that gives at least ``frames`` attention
    frames."""
    t, conv = model.frontend.transform, model.encoder.stem[0]
    padding = sum(conv._reversed_padding_repeated_twice[:2])  # of the time axis, "same" too
    mel = (frames - 1) * conv.stride[1] + conv.dilation[1] * (conv.kernel_size[1] - 1) + 1 - padding
    # the centred STFT gives 1 + samples // hop_length frames and pads by reflection
    return max(MIN_SAMPLES, t.n_fft // 2 + 1, (mel - 1) * t.hop_length)


def input_samples(model):
    """Samples of the example for the trace, and of the short and the long input of compare:
    1, 0.25 and 1.5 times ``extra_len`` where that is long enough for the model and lies on
    the right side of ``extra_len``."""
    extra_len, shortest = model.encoder.extra_len, least_samples(model, 2)  # the pooling needs 2
    ref = extra_len * model.encoder.stem[0].stride[1] * model.frontend.transform.hop_length
    short = max(ref // 4, shortest)
    if short >= least_samples(model, extra_len):
        short = shortest
    return max(ref, shortest), short, max(ref * 3 // 2, least_samples(model, extra_len + 1))


def write_onnx(model, path):
    example = noise(1, input_samples(model)[0])
    with warnings.catch_warnings(), torch.no_grad():
        # the length tests in the Python code of the model are constants in the graph
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        warnings.simplefilter("ignore", DeprecationWarning)  # dynamo=False
        warnings.filterwarnings("ignore", "Constant folding")  # skipped for a few nodes
        torch.onnx.export(
            exportable(model), (example,), path,
            input_names=["speech"], output_names=["embedding"],
            dynamic_axes={"speech": {0: "batch", 1: "samples"}, "embedding": {0: "batch"}},
            opset_version=OPSET, dynamo=False)


def compare(model, path):
    """onnx.checker, then the embeddings in ONNX Runtime against those of ``model`` for
    the two inputs of input_samples: the short one (batch of 2) must have fewer attention
    frames than ``extra_len`` (no NTK scaling), the long one more."""
    import onnx
    import onnxruntime

    onnx.checker.check_model(path, full_check=True)
    with open(path, "rb") as f:
        session = onnxruntime.InferenceSession(f.read(), providers=["CPUExecutionProvider"])
    _, short, long = input_samples(model)
    extra_len, frames = model.encoder.extra_len, []
    for speech, above in ((noise(2, short), False), (noise(1, long), True)):
        # the encoder output has one vector for each attention frame
        with torch.no_grad(), model.encoder.register_forward_hook(
                lambda module, args, out: frames.append(out.shape[-1])):
            want = model(speech)
        if not (frames[-1] > extra_len if above else frames[-1] < extra_len):
            raise SystemExit(f"the comparison input of {speech.shape[1]} samples gives "
                             f"{frames[-1]} attention frames, not "
                             f"{'more' if above else 'fewer'} than extra_len = {extra_len}; "
                             "nothing written")
        if not want.any():
            raise SystemExit("the PyTorch embedding of the comparison input is all zeros, so "
                             "there is nothing to compare; nothing written")
        got = torch.from_numpy(session.run(None, {"speech": speech.numpy()})[0])
        if got.shape != want.shape:
            raise SystemExit(f"ONNX Runtime gives the shape {tuple(got.shape)}, PyTorch "
                             f"{tuple(want.shape)}; nothing written")
        diff = ((got - want).abs().max() / want.abs().max()).item()
        print(f"{speech.shape[0]} x {speech.shape[1]} samples ({frames[-1]} attention frames): "
              f"relative difference {diff:.1e}")
        if not diff <= TOLERANCE:  # NaN too
            raise SystemExit(f"ONNX Runtime and PyTorch differ by {diff:.1e} of the largest "
                             f"value (allowed: {TOLERANCE:.0e}); nothing written")


def read_config(path):
    try:
        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except UnicodeDecodeError as e:
        raise SystemExit(f"{path} is not UTF-8 text ({e}); nothing written") from None
    if not config or not isinstance(config, dict):  # load_model takes None as the default
        raise SystemExit(f"{path} is not a mapping with the model keys; nothing written")
    return config


def refuse(path):
    raise SystemExit(f"{path} already exists; nothing is overwritten. Give an --output "
                     "that does not exist yet") from None


def publish(tmp, target, output):
    """Give the finished file ``tmp`` the name ``target`` as well, in one step that fails when
    the name is taken (by a broken link too).  ``output`` is that name as the user gave it."""
    try:
        os.link(tmp, target)
    except FileExistsError:
        refuse(output)
    except OSError as e:
        raise SystemExit(f"{output} could not be written as a hard link: {e}. If its folder "
                         "does not allow hard links (FAT and exFAT do not), write to another "
                         "folder and copy the file") from None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True, help="model weights (.pth state_dict)")
    p.add_argument("--config", default=None,
                   help="config YAML (UTF-8) with the model keys (default: released LMFT model)")
    p.add_argument("--output", required=True,
                   help=".onnx file to write; must not exist yet, and its folder must allow hard "
                        "links (FAT and exFAT do not)")
    a = p.parse_args(argv)
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"{e}: the export needs onnx and onnxruntime "
                         "(pip install onnx onnxruntime)") from None
    parent, name = os.path.split(a.output)
    if name in ("", ".", ".."):
        raise SystemExit(f"--output {a.output!r} does not end in a file name")
    # resolved once: "link/.." is the parent of the link's target, and "m.onnx/.." must not
    # make a directory m.onnx
    parent = os.path.realpath(parent or ".")
    target = os.path.join(parent, name)
    if os.path.lexists(target):
        refuse(a.output)

    model = load_model(a.ckpt, None if a.config is None else read_config(a.config))
    os.makedirs(parent, exist_ok=True)
    umask = os.umask(0)
    os.umask(umask)
    fd, tmp = tempfile.mkstemp(prefix=".export_onnx.", dir=parent)
    try:
        os.close(fd)
        write_onnx(model, tmp)
        compare(model, tmp)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp made it 0600
        size = os.path.getsize(tmp)
        publish(tmp, target, a.output)
    finally:
        try:
            os.unlink(tmp)
        except OSError as e:
            print(f"the temporary file {tmp} could not be removed: {e}", file=sys.stderr)
    # the file is there: a path that stdout cannot encode must not end the run with an error
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    shown = target.encode(encoding, "backslashreplace").decode(encoding)
    print(f"{shown}: {size / 2**20:.1f} MiB, opset {OPSET}")


if __name__ == "__main__":
    main()
