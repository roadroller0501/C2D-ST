"""CPU tests of the model code: the padded neighborhood-attention path against an
fp64 reference (short axes included), very short audio, LMFT_CONFIG against the
recipe YAMLs, from_pretrained with a recipe conf."""
import copy
import os
import sys

import pytest
import torch
import yaml

from c2dst.model import LMFT_CONFIG, C2DST
from c2dst.nn.attention import NAttn1DDecayRpbv1, NAttn2DDecayRpbv1
from c2dst.nn.pooling import MIN_SAMPLES, ChnAttnStatPooling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _yaml(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# padded NA path (CPU) vs a direct fp64 definition
# --------------------------------------------------------------------------- #
def na_reference(q, k, v, rpb, rpe, Kh, Kw):
    """Unpadded definition: the centred Kh x Kw window, slots outside the grid skipped.
    q, k, v: (B, heads, H, W, D); rpb: (heads, 2Kh-1, 2Kw-1); rpe: (heads, Kh*Kw, D)."""
    B, nh, H, W, D = q.shape
    Ph, Pw = Kh // 2, Kw // 2
    hh = torch.arange(H)
    ww = torch.arange(W)
    logits, vals = [], []
    for th in range(Kh):
        for tw in range(Kw):
            kh, kw = hh + th - Ph, ww + tw - Pw
            ok = ((kh >= 0) & (kh < H))[:, None] & ((kw >= 0) & (kw < W))[None, :]
            ks = k[:, :, kh.clamp(0, H - 1)][:, :, :, kw.clamp(0, W - 1)]
            vs = v[:, :, kh.clamp(0, H - 1)][:, :, :, kw.clamp(0, W - 1)]
            s = (q * ks).sum(-1) + rpb[:, th + Kh - 1 - Ph, tw + Kw - 1 - Pw].view(1, nh, 1, 1)
            logits.append(s.masked_fill(~ok, float("-inf")))
            vals.append(vs + rpe[:, th * Kw + tw].view(1, nh, 1, 1, D))
    p = torch.stack(logits, -1).softmax(-1)
    return sum(p[..., t, None] * vs for t, vs in enumerate(vals))


def _module_reference(m, x, kind):
    """The module's forward computed with na_reference (fp64)."""
    if kind == "1d":
        B, L, C = x.shape
        x = x[:, None]  # (B, 1, L, C)
    B, H, W, C = x.shape
    qkv = m.qkv(x).reshape(B, H, W, m.n_head, 3 * m.d_head).permute(0, 3, 1, 2, 4)
    q, k, v = torch.split(qkv, [m.d_head] * 3, dim=-1)
    if kind == "1d":
        K = m.kernel_size[0]
        out = na_reference(q * m.scale, k, v, m.rpb[:, None], m.rpe, 1, K)
    else:
        out = na_reference(q * m.scale, k, v, m.rpb, m.rpe, *m.kernel_size)
    out = m.proj(out.permute(0, 2, 3, 1, 4).reshape(B, H, W, C))
    return out[:, 0] if kind == "1d" else out


@pytest.fixture
def padded_path(monkeypatch):
    monkeypatch.setenv("C2DST_NA_FUSED", "0")


@pytest.mark.parametrize("L", [1, 7, 14, 15, 16, 40])
def test_padded_1d_vs_reference(L, padded_path):
    torch.manual_seed(0)
    m = NAttn1DDecayRpbv1(144, 9, 31).double()
    with torch.no_grad():
        m.rpb.normal_(0, 0.5)
        m.rpe.normal_(0, 0.3)
    x = torch.randn(2, L, 144, dtype=torch.float64)
    with torch.no_grad():
        err = (m(x) - _module_reference(m, x, "1d")).abs().max().item()
    assert err < 1e-10, err


@pytest.mark.parametrize("hw,K", [((1, 1), 7), ((2, 3), 7), ((3, 2), 7), ((5, 3), 7),
                                  ((6, 13), 7), ((9, 4), (5, 3)), ((1, 6), (5, 3))])
def test_padded_2d_vs_reference(hw, K, padded_path):
    torch.manual_seed(0)
    m = NAttn2DDecayRpbv1(48, 2, K).double()
    with torch.no_grad():
        m.rpb.normal_(0, 0.5)
        m.rpe.normal_(0, 0.3)
    x = torch.randn(2, *hw, 48, dtype=torch.float64)
    with torch.no_grad():
        err = (m(x) - _module_reference(m, x, "2d")).abs().max().item()
    assert err < 1e-10, err


# --------------------------------------------------------------------------- #
# short audio
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def lmft_model():
    torch.manual_seed(0)
    return C2DST.from_config(None).eval()


@pytest.mark.parametrize("n", [100, 300, MIN_SAMPLES - 1])
def test_too_short_raises(lmft_model, n):
    with torch.inference_mode(), pytest.raises(ValueError, match="0.03 s"):
        lmft_model(torch.randn(1, n))


@pytest.mark.parametrize("n", [MIN_SAMPLES, 4000])  # 0.03 s, 0.25 s
def test_short_audio_embeds(lmft_model, n, padded_path):
    with torch.inference_mode():
        e = lmft_model(torch.randn(1, n))
    assert e.shape == (1, 192) and torch.isfinite(e).all()


def test_pooling_one_frame_raises():
    with pytest.raises(ValueError, match="at least 2 frames"):
        ChnAttnStatPooling(8)(torch.randn(2, 8, 1))


# --------------------------------------------------------------------------- #
# LMFT_CONFIG and the recipe YAMLs
# --------------------------------------------------------------------------- #
ESPNET_MODEL_KEYS = ("frontend", "frontend_conf", "encoder", "encoder_conf", "pooling",
                     "projector", "projector_conf", "loss", "loss_conf")


def test_espnet_lmft_yaml():
    c = _yaml("recipes/espnet/conf/c2dst_lmft.yaml")
    for key in ESPNET_MODEL_KEYS:
        assert c[key] == LMFT_CONFIG[key], key
    assert (c.get("pooling_conf") or {}) == LMFT_CONFIG["pooling_conf"]


def test_espnet_pretrain_yaml():
    c = _yaml("recipes/espnet/conf/c2dst_pretrain.yaml")
    want = copy.deepcopy(LMFT_CONFIG)
    want["encoder_conf"]["extra_len"] = 150
    want["loss_conf"] = {"margin": 0.2, "scale": 32, "t": 3, "lambda_": 0.7}  # no jt
    for key in ESPNET_MODEL_KEYS:
        assert c[key] == want[key], key


@pytest.mark.parametrize("name,extra_len", [("c2dst_infer", 300), ("c2dst_lmft", 300),
                                            ("c2dst_pretrain", 150)])
def test_wespeaker_yamls(name, extra_len):
    c = _yaml(f"recipes/wespeaker/conf/{name}.yaml")
    enc = dict(LMFT_CONFIG["encoder_conf"], extra_len=extra_len)
    assert c["model"] == "C2DST"
    assert c["model_args"]["encoder_conf"] == enc
    assert c["model_args"]["embed_dim"] == LMFT_CONFIG["projector_conf"]["output_size"]
    ds = c["dataset_args"]
    assert ds["frontend"] == LMFT_CONFIG["frontend"]
    assert ds["melspec_torch_fix_args"] == LMFT_CONFIG["frontend_conf"]
    pa = c["projection_args"]
    lc = LMFT_CONFIG["loss_conf"]
    assert (pa["project_type"], pa["scale"], pa["t"], pa["lanbuda"], pa["margin_type"]) == \
        ("sphereface2", lc["scale"], lc["t"], lc["lambda_"], "C")
    if name != "c2dst_infer":
        m = c["margin_update"]
        margin = 0.2 if name == "c2dst_pretrain" else lc["margin"]
        assert m["initial_margin"] == m["final_margin"] == margin


# --------------------------------------------------------------------------- #
# from_pretrained with a recipe conf (no spk_num) and a head checkpoint
# --------------------------------------------------------------------------- #
def test_from_pretrained_recipe_yaml_with_loss(tmp_path):
    torch.manual_seed(0)
    src = C2DST.from_config(None, with_loss=True)
    path = tmp_path / "with_loss.pth"
    torch.save(src.state_dict(), path)
    conf = os.path.join(ROOT, "recipes/espnet/conf/c2dst_lmft.yaml")
    assert "spk_num" not in _yaml("recipes/espnet/conf/c2dst_lmft.yaml")
    m = C2DST.from_pretrained(path, conf)
    assert m.loss.out_features == 5994 and m.loss.weight.shape == (17982, 192)
    assert torch.equal(m.loss.weight, src.loss.weight)
    m2 = C2DST.from_pretrained(path, conf, with_loss=False)
    assert m2.loss is None


def test_from_pretrained_head_without_a_class_count(tmp_path):
    """with_loss=True, no spk_num in the config, no head in the file."""
    path = tmp_path / "no_head.pth"
    torch.save(C2DST.from_config(None).state_dict(), path)
    conf = _yaml("recipes/espnet/conf/c2dst_lmft.yaml")
    with pytest.raises(ValueError, match=r"no spk_num and .*no_head\.pth has no head"):
        C2DST.from_pretrained(path, conf, with_loss=True)
    assert C2DST.from_pretrained(path, conf).loss is None
    with pytest.raises(RuntimeError, match="loss.weight"):  # spk_num given: strict load
        C2DST.from_pretrained(path, dict(conf, spk_num=4), with_loss=True)


# --------------------------------------------------------------------------- #
# pooling chn_attn_stat only from configs of ESPnet < 202409
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("version,pooling,ok", [
    ("202402", "chn_attn_stat", True), (202402, "chn_attn_stat", True),
    ("202409", "chn_attn_stat", False), ("202612.post1", "chn_attn_stat", False),
    (None, "chn_attn_stat", False), ("202612.post1", "chn_attn_stat_legacy", True),
    (None, "chn_attn_stat_legacy", True)])
def test_pooling_version_rule(version, pooling, ok):
    cfg = dict(copy.deepcopy(LMFT_CONFIG), pooling=pooling)
    if version is not None:
        cfg["version"] = version
    if ok:
        assert isinstance(C2DST.from_config(cfg).pooling, ChnAttnStatPooling)
    else:
        with pytest.raises(ValueError, match="chn_attn_stat_legacy"):
            C2DST.from_config(cfg)


def test_from_pretrained_paper_style_config(tmp_path):
    """An ESPnet 202402 config.yaml (pooling chn_attn_stat) loads the release-shaped weights."""
    torch.manual_seed(0)
    path = tmp_path / "m.pth"
    torch.save(C2DST.from_config(None).state_dict(), path)
    cfg = dict(copy.deepcopy(LMFT_CONFIG), pooling="chn_attn_stat", version="202402")
    conf = tmp_path / "config.yaml"
    conf.write_text(yaml.safe_dump(cfg))
    C2DST.from_pretrained(path, str(conf))
    cfg["version"] = "202612.post1"
    conf.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        C2DST.from_pretrained(path, str(conf))



@pytest.mark.parametrize("cc,native", [((7, 5), False), ((8, 0), True), ((9, 0), True)])
def test_native_bf16(monkeypatch, cc, native):
    from c2dst.amp import native_bf16

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cc)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **k: True)  # also on sm75
    assert native_bf16("cuda:0") is native
    assert native_bf16(torch.device("cuda", 1)) is native
    assert native_bf16("cpu") is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert native_bf16() is False


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_rope_against_complex_reference(dtype):
    """RoPE helpers of c2dst.nn.attention against a complex-number reference: pair
    (2i, 2i + 1) as a complex number times exp(j * position * rate_i)."""
    from c2dst.nn.attention import ntk_scaled_freqs, rope_inv_freq, rope_qk

    d_head, n_head, base = 24, 3, 500
    rates = rope_inv_freq(d_head, base, n_head)
    ref_rates = 1.0 / base ** (torch.arange(0, d_head, 2).float() / d_head)
    assert rates.shape == (n_head, d_head // 2)
    assert torch.equal(rates, ref_rates.expand(n_head, -1))

    def reference(x, r):
        L = x.shape[1]
        ang = torch.arange(L, dtype=torch.float64)[:, None, None] * r.double()[None]
        z = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2).contiguous())
        return torch.view_as_real(z * torch.polar(torch.ones_like(ang), ang)).flatten(-2)

    g = torch.Generator().manual_seed(0)
    for L, r in ((7, rates), (400, ntk_scaled_freqs(rates, 400, 300, d_head, base))):
        q = torch.randn(2, L, n_head, d_head, generator=g).to(dtype)
        k = torch.randn(2, L, n_head, d_head, generator=g).to(dtype)
        rq, rk = rope_qk(q, k, r)
        assert rq.dtype == dtype and rq.shape == q.shape
        tol = 1e-4 if dtype == torch.float32 else 1e-2
        for got, x in ((rq, q), (rk, k)):
            assert torch.allclose(got.double(), reference(x, r), atol=tol * max(1, L / 50), rtol=tol)
        # a rotation keeps the norm of every pair
        n0 = q.double().reshape(2, L, n_head, -1, 2).norm(dim=-1)
        n1 = rq.double().reshape(2, L, n_head, -1, 2).norm(dim=-1)
        assert torch.allclose(n0, n1, atol=tol * 10)


def test_from_pretrained_rejects_wrapped_and_prefixed(tmp_path):
    """Stage 3 loads the model file with from_pretrained before extraction: a training
    checkpoint ({"model": state_dict}) and DDP 'module.' keys fail, a release-style
    state_dict loads."""
    model = C2DST.from_config()
    state = model.state_dict()
    good = tmp_path / "good.pth"
    torch.save(state, good)
    C2DST.from_pretrained(good)
    wrapped = tmp_path / "checkpoint.pth"
    torch.save({"model": state, "epoch": 3}, wrapped)
    with pytest.raises(ValueError, match="not a state_dict of tensors"):
        C2DST.from_pretrained(wrapped)
    prefixed = tmp_path / "ddp.pth"
    torch.save({f"module.{k}": v for k, v in state.items()}, prefixed)
    with pytest.raises(ValueError, match="start with 'module.'"):
        C2DST.from_pretrained(prefixed)
    partial = tmp_path / "partial.pth"
    torch.save({k: v for k, v in state.items() if not k.startswith("projector.")}, partial)
    with pytest.raises(RuntimeError, match="Missing key"):
        C2DST.from_pretrained(partial)

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
