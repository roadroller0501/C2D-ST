"""ESPnet plugin for C2D-ST (tested on ESPnet v.202612.post1).

``register()`` adds the C2D-ST classes to the stock ESPnet ``SpeakerTask``
choices, so unmodified ESPnet recipes can train and extract with them:

    frontend      melspec_torch_fix
    encoder       redimnat1_encoder
    pooling       chn_attn_stat_legacy   (ESPnet <= 202402 global std)
    loss          sphereface2
    preprocessor  spkfull
    scheduler     cosineannealingwarmuprestartsfix
    iterator      iterator_type: random (each utterance at most once per epoch,
                  speakers shuffled; needs category2utt next to wav.scp)

The projector is ESPnet's own ``rawnet3`` (unchanged since 202402).

Launchers that call ``register()`` and then the stock entry point with the same
arguments: ``python -m c2dst.espnet.spk_train`` and
``python -m c2dst.espnet.spk_embed_extract`` (the latter with the ESPnet 202402
extractor).  ``python -m c2dst.install_pth`` makes every Python process register
on import of ``espnet2.tasks.spk``, so ``spk.sh`` works unchanged.

Adapters reconcile the interface changes since ESPnet 202402 without touching
parameters, so 202402 checkpoints load unchanged:
  * encoder: ``forward(feats, feat_lengths)`` returns ``(frames, frame_lengths)``
  * loss: returns ``(loss, accuracy, logits)`` (accuracy and logits are None)

``SpeakerTask.build_model`` is wrapped for models with the C2D-ST encoder
(``redimnat1_encoder``): ``pooling: chn_attn_stat`` in a config of ESPnet before
202409 (the paper's config.yaml files say 202402) builds ``chn_attn_stat_legacy``,
the pooling those configs meant; with a later or missing ``version`` (e.g. a conf
trained or written by this ESPnet) it raises, because ESPnet's own chn_attn_stat
changed in 202409 (``c2dst.model.check_pooling``).  Other models are unchanged.

With ``use_amp: true`` on a GPU without native bf16, ESPnet's training epochs
of a model that contains the C2D-ST encoder autocast to float16 (with ESPnet's
GradScaler) instead of (emulated) bfloat16: register() wraps
``Trainer.train_one_epoch`` so that ``espnet2.train.trainer.autocast_args`` is
cleared for the duration of such a call and restored afterwards.  Validation
needs nothing: the speaker task's SpkTrainer.validate_one_epoch runs without
autocast (fp32).  Other models, and everything outside those
calls, keep ESPnet's setting.
"""
import contextlib
import copy

import torch

from c2dst.amp import native_bf16

_REGISTERED = False


def _frame_lengths(feat_lengths, t_in: int, t_out: int):
    if t_in == t_out:
        return feat_lengths
    out = torch.ceil(feat_lengths.to(torch.float64) * t_out / t_in).long()
    return out.clamp(min=1, max=t_out)


def _encoder_adapter(core_cls, abs_encoder):
    def forward(self, xs_pad, ilens=None, prev_states=None):
        frames = core_cls.forward(self, xs_pad)  # (B, D, T')
        if ilens is None:
            return frames
        return frames, _frame_lengths(ilens, xs_pad.size(1), frames.size(-1))

    return type(core_cls.__name__, (core_cls, abs_encoder), {
        "forward": forward, "__module__": __name__, "__doc__": core_cls.__doc__,
    })


def _loss_adapter(core_cls, abs_loss):
    def forward(self, x, label=None):
        return core_cls.forward(self, x, label), None, None

    return type(core_cls.__name__, (core_cls, abs_loss), {
        "forward": forward, "__module__": __name__, "__doc__": core_cls.__doc__,
    })


def _plain_adapter(core_cls, abs_cls):
    return type(core_cls.__name__, (core_cls, abs_cls), {
        "__module__": __name__, "__doc__": core_cls.__doc__,
    })


def _add(choices, name, cls):
    if choices.base_type is not None and not issubclass(cls, choices.base_type):
        raise TypeError(f"{cls} is not a {choices.base_type}")
    choices.classes[name] = cls


def _has_c2dst_encoder(model) -> bool:
    from c2dst.nn.encoder import RedimNATv1

    return model is not None and any(isinstance(m, RedimNATv1) for m in model.modules())


@contextlib.contextmanager
def fp16_autocast_scope(model):
    """ESPnet's trainer autocasts to bfloat16 whenever torch.cuda.is_bf16_supported()
    is true, which PyTorch 2.x also reports on GPUs that only emulate bf16 (Turing
    and older, e.g. RTX 2080 Ti / TITAN RTX; slower than fp32 there).  For a C2D-ST
    model on such a GPU, empty ``autocast_args`` (torch.autocast("cuda") defaults
    to float16; ESPnet's GradScaler is on with use_amp) inside this scope only."""
    import espnet2.train.trainer as trainer

    args = getattr(trainer, "autocast_args", None)
    if (not args or not torch.cuda.is_available() or native_bf16()
            or not _has_c2dst_encoder(model)):
        yield
        return
    saved = dict(args)
    args.clear()
    try:
        yield
    finally:
        args.clear()
        args.update(saved)


# original Trainer methods, looked up at call time (tests replace them)
_ORIG = {}


def _wrap_epoch_method(name):
    def method(cls, *args, **kwargs):
        model = kwargs.get("model", args[0] if args else None)
        with fp16_autocast_scope(model):
            return _ORIG[name](cls, *args, **kwargs)

    method.__name__ = name
    return classmethod(method)


def _install_amp_scope():
    from espnet2.train.trainer import Trainer

    for name in ("train_one_epoch",):  # SpkTrainer validates without autocast
        if name not in _ORIG:
            _ORIG[name] = getattr(Trainer, name).__func__
            setattr(Trainer, name, _wrap_epoch_method(name))


def c2dst_pooling_args(args):
    """``args`` for SpeakerTask.build_model, with ``pooling: chn_attn_stat`` of a C2D-ST
    model resolved as ``c2dst.model.check_pooling`` does: a copy with
    ``chn_attn_stat_legacy`` when ``args.version`` is before 202409, ValueError otherwise.
    Other models and other poolings: ``args`` itself."""
    from c2dst.model import check_pooling

    if str(getattr(args, "encoder", None) or "").lower() != "redimnat1_encoder":
        return args
    if str(getattr(args, "pooling", None) or "").lower() != "chn_attn_stat":
        return args
    check_pooling(vars(args))  # raises unless version < 202409
    args = copy.copy(args)
    args.pooling = "chn_attn_stat_legacy"
    return args


def _install_build_model_check(task_cls):
    if "build_model" in _ORIG:
        return

    def build_model(cls, args):
        return _ORIG["build_model"](cls, c2dst_pooling_args(args))

    _ORIG["build_model"] = task_cls.build_model.__func__
    task_cls.build_model = classmethod(build_model)


def register():
    """Register the C2D-ST classes into ESPnet's SpeakerTask (idempotent).
    ``importlib.reload(espnet2.tasks.spk)`` afterwards drops the registration, and calling
    this again in the same process does not bring it back."""
    global _REGISTERED
    if _REGISTERED:
        return
    from espnet2.asr.encoder.abs_encoder import AbsEncoder
    from espnet2.asr.frontend.abs_frontend import AbsFrontend
    from espnet2.spk.loss.abs_loss import AbsLoss
    from espnet2.spk.pooling.abs_pooling import AbsPooling
    from espnet2.tasks import abs_task
    from espnet2.tasks import spk as spk_task

    from c2dst.espnet.preprocessor import SpkPreprocessorFull
    from c2dst.espnet.random_iterator import register_random_iterator
    from c2dst.espnet.scheduler import CosineAnnealingWarmupRestartsFix
    from c2dst.model import get_class

    _add(spk_task.frontend_choices, "melspec_torch_fix",
         _plain_adapter(get_class("frontend", "melspec_torch_fix"), AbsFrontend))
    _add(spk_task.encoder_choices, "redimnat1_encoder",
         _encoder_adapter(get_class("encoder", "redimnat1_encoder"), AbsEncoder))
    _add(spk_task.pooling_choices, "chn_attn_stat_legacy",
         _plain_adapter(get_class("pooling", "chn_attn_stat_legacy"), AbsPooling))
    _add(spk_task.loss_choices, "sphereface2",
         _loss_adapter(get_class("loss", "sphereface2"), AbsLoss))
    _add(spk_task.preprocessor_choices, "spkfull", SpkPreprocessorFull)
    abs_task.scheduler_classes["cosineannealingwarmuprestartsfix"] = (
        CosineAnnealingWarmupRestartsFix
    )
    register_random_iterator(spk_task.SpeakerTask)
    _install_build_model_check(spk_task.SpeakerTask)
    _install_amp_scope()
    _REGISTERED = True


def install_extract_embed():
    """Replace SpeakerTask's extractor with the ESPnet 202402 one (also reads a
    plain utterance list, not only trial pairs; see extract_embed.py)."""
    from espnet2.tasks.spk import SpeakerTask

    from c2dst.espnet.extract_embed import extract_embed

    SpeakerTask.trainer.extract_embed = classmethod(extract_embed)


__all__ = ["register", "install_extract_embed", "c2dst_pooling_args", "native_bf16"]
