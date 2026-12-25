"""c2dst.nn.natten_triton against a reference written here (dilation, causal axes, borders),
its argument checks and geometry cache, and when the Triton kernels run.  The CUDA cases run
when CUDA is available, those of the Triton kernels when it also has compute capability 7.5
or higher and Triton."""
import sys
import weakref

import pytest
import torch

from c2dst.nn import natten_triton as nt

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# --------------------------------------------------------------------------- #
# values and gradients against the definition
# --------------------------------------------------------------------------- #
def _axis(L, K, d, causal):
    """For every query i: its K keys (None: no key in that slot).  The keys are positions
    i +- n * d: the K nearest ones, moved inwards at the borders, or, for a causal axis, i and
    the up to K - 1 positions before it."""
    out = []
    for i in range(L):
        group = [j for j in range(L) if (j - i) % d == 0]
        p = group.index(i)
        if causal:
            keys = group[max(0, p - K + 1):p + 1]
        else:
            first = min(max(p - K // 2, 0), len(group) - K)
            keys = group[first:first + K]
        out.append(keys + [None] * (K - len(keys)))
    return out


def _tables(H, W, ks, dil, causal):
    """key index, valid, rpb row and column of every (query, slot)."""
    ah, aw = _axis(H, ks[0], dil[0], causal[0]), _axis(W, ks[1], dil[1], causal[1])
    rows = [[(0, 0, 0, 0) if kh is None or kw is None else
             (kh * W + kw, 1, (kh - h) // dil[0] + ks[0] - 1, (kw - w) // dil[1] + ks[1] - 1)
             for kh in ah[h] for kw in aw[w]] for h in range(H) for w in range(W)]
    key, valid, rh, rw = torch.tensor(rows).unbind(-1)
    return key, valid.bool(), rh, rw


def _reference(q, k, v, a, rpb, tables):
    """(qk, av) of (B, heads, N, D) inputs; rpb (heads, 2Kh-1, 2Kw-1) or None."""
    key, valid, rh, rw = tables
    qk = (q[:, :, :, None] * k[:, :, key]).sum(-1)
    if rpb is not None:
        qk = qk + rpb[:, rh, rw]
    return (qk.masked_fill(~valid, float("-inf")),
            ((a * valid)[..., None] * v[:, :, key]).sum(3))


GEOMETRIES = [  # spatial size, kernel, dilation, causal
    ((17,), 7, 1, False), ((17,), 5, 3, False), ((15,), 5, 3, False), ((18,), 3, 4, False),
    ((17,), 7, 1, True), ((17,), 5, 3, True), ((15,), 5, 3, True),
    ((9, 11), 7, 1, False), ((13, 11), (5, 3), (2, 3), False), ((10, 12), 5, 2, False),
    ((9, 11), 5, 1, True), ((13, 11), (3, 5), (1, 2), (True, False)),
    ((13, 11), (5, 3), (2, 3), (False, True)), ((12, 9), 3, (4, 2), True)]


@pytest.mark.parametrize("path", ["cpu", "cuda", "cuda-no-triton"])
@pytest.mark.parametrize("size,K,d,causal", GEOMETRIES, ids=str)
def test_ops_against_the_definition(monkeypatch, path, size, K, d, causal):
    dev = path[:4].rstrip("-")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if path == "cuda-no-triton":
        monkeypatch.setenv("C2DST_NA_TRITON", "0")
    elif dev == "cuda" and not nt.triton_enabled(torch.empty(1, device=dev)):
        pytest.skip("needs Triton, compute capability >= 7.5 and C2DST_NA_TRITON not 0")
    n = len(size)
    pair = lambda x: (x,) * n if not isinstance(x, tuple) else x  # noqa: E731
    lead = (1,) * (2 - n)
    H, W = lead + size
    ks, dil, cau = lead + pair(K), lead + pair(d), (False,) * (2 - n) + pair(causal)
    tables = _tables(H, W, ks, dil, cau)
    B, nh, D, N, KK = 2, 3, 20, H * W, ks[0] * ks[1]
    gen = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    ref = [rand(B, nh, N, D), rand(B, nh, N, D), rand(B, nh, N, D), rand(B, nh, N, KK)]
    if not any(cau):  # rpb is not defined for causal axes
        ref.append(rand(nh, 2 * ks[0] - 1, 2 * ks[1] - 1))
    new = [t.view(B, nh, *size, -1) for t in ref[:4]] + \
          [t.view(nh, *(2 * k - 1 for k in pair(K))) for t in ref[4:]]
    new = [t.to(dev, torch.float32).requires_grad_(True) for t in new]
    ref = [t.requires_grad_(True) for t in ref]
    g_qk, g_av = rand(B, nh, N, KK), rand(B, nh, N, D)

    want = _reference(*ref[:4], ref[4] if len(ref) > 4 else None, tables)
    qk, av = (nt.na1d_qk, nt.na1d_av) if n == 1 else (nt.na2d_qk, nt.na2d_av)
    got = (qk(new[0], new[1], K, d, causal, rpb=new[4] if len(new) > 4 else None),
           av(new[3], new[2], K, d, causal))
    torch.autograd.backward(want, (g_qk, g_av))  # also non-zero in the slots without a key
    torch.autograd.backward(got, [g.view_as(y).to(y) for g, y in zip((g_qk, g_av), got)])
    names = ("qk", "av", "dq", "dk", "dv", "da", "drpb")
    for name, a, b in zip(names, [*got, *(t.grad for t in new)], [*want, *(t.grad for t in ref)]):
        torch.testing.assert_close(a.detach().cpu().double().view_as(b), b.detach(), rtol=1e-5,
                                   atol=1e-5, msg=lambda m: f"{name}: {m}")


@pytest.mark.parametrize("dev", DEVICES)
def test_shape_checks(dev):
    q = torch.randn(2, 3, 10, 12, 8, device=dev)
    a = nt.na2d_qk(q, q, 7, rpb=torch.randn(3, 13, 13, device=dev))
    for bad in (torch.randn(3, 13, 12, device=dev), torch.randn(3, 13, device=dev),
                torch.randn(2, 13, 13, device=dev)):
        with pytest.raises(ValueError):
            nt.na2d_qk(q, q, 7, rpb=bad)
    for bad in (a[:1], a[..., :48], a.reshape(2, 3, 120, 49)):
        with pytest.raises(ValueError):
            nt.na2d_av(bad, q, 7)
    with pytest.raises(ValueError):
        nt.na2d_qk(q[0], q[0], 7)
    q1 = torch.randn(2, 3, 20, 8, device=dev)
    with pytest.raises(ValueError):
        nt.na1d_qk(q1, q1, 7, rpb=torch.randn(3, 13, 13, device=dev))
    assert nt.na1d_qk(q1, q1, 7, rpb=torch.randn(3, 13, device=dev)).shape == (2, 3, 20, 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rpb_device_check():
    q = torch.randn(1, 2, 9, 9, 8, device="cuda")
    with pytest.raises(ValueError):
        nt.na2d_qk(q, q, 7, rpb=torch.randn(2, 13, 13))


@pytest.mark.parametrize("other", ["k", "v", "rpb", "rpe"])
@pytest.mark.parametrize("dim", [1, 2])
def test_fused_device_check(dim, other):
    from c2dst.nn import na_fused

    size, K = (9, 11)[:dim], 7
    x = {n: torch.randn(1, 2, *size, 8) for n in "qkv"}
    x["rpb"] = torch.randn(2, *(2 * K - 1,) * dim)
    x["rpe"] = torch.randn(2, K ** dim, 8)
    x[other] = x[other].to("meta")
    with pytest.raises(ValueError, match=f"{other} on meta, q on cpu"):
        (na_fused.na1d_fused if dim == 1 else na_fused.na2d_fused)(*x.values(), K)


@pytest.mark.parametrize("dev", DEVICES)
def test_cache_from_inference_mode_usable_with_autograd(dev):
    nt._GEOM_CACHE.clear()
    x = torch.randn(1, 2, 9, 9, 8, device=dev)
    with torch.inference_mode():
        nt.na2d_av(nt.na2d_qk(x, x, 7), x, 7)
    xr = x.clone().requires_grad_(True)
    nt.na2d_av(nt.na2d_qk(xr, xr, 7).softmax(-1), xr, 7).sum().backward()
    assert xr.grad is not None


def test_cache_bounded():
    nt._GEOM_CACHE.clear()
    first = weakref.ref(nt._get_geom(1, 39, (1, 7), (1, 1), (False, False), "cpu").w["keys"])
    for L in range(40, 40 + 3 * nt._GEOM_CACHE_SIZE):
        nt._get_geom(1, L, (1, 7), (1, 1), (False, False), "cpu")
    assert len(nt._GEOM_CACHE) == nt._GEOM_CACHE_SIZE
    assert first() is None  # nothing else holds the index tables of a dropped geometry


def test_cache_byte_budget(monkeypatch):
    monkeypatch.setattr(nt, "_GEOM_CACHE_BYTES", 1 << 20)  # 1 MiB
    nt._GEOM_CACHE.clear()
    x_small = torch.randn(1, 2, 20, 20, 8)  # flat tables 400 * 49 * 17 B = 333 kB
    for W in range(20, 30):
        x = torch.randn(1, 2, 20, W, 8)
        nt.na2d_qk(x, x, 7)  # the CPU path builds the flat tables
        assert nt._cache_bytes() <= 1 << 20
    assert 1 <= len(nt._GEOM_CACHE) < 10
    # a geometry whose flat tables alone exceed the budget: computed, not kept
    big = torch.randn(1, 1, 60, 60, 8)  # 3600 * 49 * 17 B = 3.0 MB
    nt.na2d_qk(big, big, 7)
    geo = nt._get_geom(60, 60, (7, 7), (1, 1), (False, False), "cpu")
    assert geo._flat is None
    assert nt._cache_bytes() <= 1 << 20
    nt.na2d_qk(x_small, x_small, 7)
    assert nt._cache_bytes() <= 1 << 20
    # flat tables within the budget (1,047,914 B), over it with the axis tables: not kept
    edge = torch.randn(1, 1, 34, 37, 8)
    nt.na2d_qk(edge, edge, 7)
    assert nt._get_geom(34, 37, (7, 7), (1, 1), (False, False), "cpu")._flat is None
    assert nt._cache_bytes() <= 1 << 20
    # axis tables alone over the budget: returned, not kept, the others stay
    before = list(nt._GEOM_CACHE)
    geo = nt._get_geom(1, 3000, (1, 31), (1, 1), (False, False), "cpu")
    assert geo.W == 3000 and geo.nbytes() > 1 << 20
    assert list(nt._GEOM_CACHE) == before and nt._cache_bytes() <= 1 << 20


# --------------------------------------------------------------------------- #
# when Triton runs: compute capability >= 7.5, C2DST_NA_TRITON (CPU-runnable)
# --------------------------------------------------------------------------- #
def _fake_cuda(d=24):
    from types import SimpleNamespace

    return SimpleNamespace(is_cuda=True, device=SimpleNamespace(index=0), shape=(1, 2, 5, d))


@pytest.mark.parametrize("cc,env,ok", [((6, 1), None, False), ((7, 0), None, False),
                                       ((7, 5), None, True), ((8, 0), "0", False),
                                       ((8, 0), "1", True)])
def test_triton_gate(monkeypatch, cc, env, ok):
    from c2dst.nn import na_fused

    monkeypatch.setattr(nt, "_HAS_TRITON", True)
    monkeypatch.setattr(na_fused, "_HAS_TRITON", True)
    monkeypatch.setattr(nt, "_CC_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cc)
    if env is None:
        monkeypatch.delenv("C2DST_NA_TRITON", raising=False)
    else:
        monkeypatch.setenv("C2DST_NA_TRITON", env)
    t = _fake_cuda()
    assert nt.triton_enabled(t) == ok
    assert nt._use_triton(t, t) == ok
    assert na_fused.available(t) == ok
    assert not na_fused.available(_fake_cuda(d=160))  # head dim > 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_forced_pytorch_path_on_cuda(monkeypatch):
    from c2dst.nn import na_fused
    from c2dst.nn.attention import NAttn2DDecayRpbv1

    torch.manual_seed(0)
    m = NAttn2DDecayRpbv1(48, 2, 7).cuda()
    x = torch.randn(2, 12, 9, 48, device="cuda")
    with torch.no_grad():
        ref = m(x)  # default path (fused Triton when available)
        calls = []
        monkeypatch.setenv("C2DST_NA_TRITON", "0")
        monkeypatch.setattr(na_fused, "_NAFused", None)  # would fail if used
        monkeypatch.setattr(nt._NAQK, "apply", lambda *a: calls.append(1))
        out = m(x)
    assert calls == [] and out.is_cuda
    assert (out - ref).abs().max().item() < 1e-4



def test_fused_available_needs_a_tensor(monkeypatch):
    from c2dst.nn import na_fused

    monkeypatch.setattr(na_fused, "_HAS_TRITON", True)
    assert not na_fused.available()


@pytest.mark.parametrize("val,ok", [("16", True), ("1", True), ("24", False), ("0", False),
                                    ("-8", False), ("x", False)])
@pytest.mark.parametrize("name", ["NA_FUSED_BQ", "NA_FUSED_TW", "NA_FUSED_NW",
                                  "NA_TRITON_BQ", "NA_TRITON_TW", "NA_TRITON_NW"])
def test_tile_env_power_of_two(monkeypatch, name, val, ok):
    pytest.importorskip("triton")
    from c2dst.nn import na_fused

    monkeypatch.setenv(name, val)
    if name.startswith("NA_FUSED"):
        cfg = lambda: na_fused._cfg(20, 30, 24, "fwd")  # noqa: E731
    else:
        from types import SimpleNamespace

        cfg = lambda: nt._cfg(SimpleNamespace(H=20, W=30), 24, "qk")  # noqa: E731
    if ok:
        cfg()
    else:
        with pytest.raises(ValueError, match=f"{name} must be a power of two"):
            cfg()


def test_install_pth_remove_missing(tmp_path, monkeypatch, capsys):
    import sysconfig

    from c2dst import install_pth

    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(tmp_path)})
    install_pth.main(["--remove"])
    assert "nothing to remove" in capsys.readouterr().out
    install_pth.main([])
    assert (tmp_path / install_pth.NAME).exists()
    install_pth.main(["--remove"])
    assert "removed" in capsys.readouterr().out.splitlines()[-1]
    assert not (tmp_path / install_pth.NAME).exists()


@pytest.mark.parametrize("cc,fused,d,path", [
    ((7, 5), None, 24, "cuda-triton-fused"), ((7, 5), "0", 24, "cuda-triton-unfused"),
    ((7, 0), None, 24, "cuda-no-triton"), ((7, 5), None, 160, "cuda-no-triton"),
    ((7, 5), "0", 160, "cuda-no-triton")])
def test_na_path_rule(monkeypatch, cc, fused, d, path):
    """c2dst.nn.attention's path decision (what run_c2dst.sh stamps), head dim included."""
    from c2dst.nn import attention, na_fused

    monkeypatch.setattr(nt, "_HAS_TRITON", True)
    monkeypatch.setattr(na_fused, "_HAS_TRITON", True)
    monkeypatch.setattr(nt, "_CC_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: cc)
    monkeypatch.delenv("C2DST_NA_TRITON", raising=False)
    if fused is None:
        monkeypatch.delenv("C2DST_NA_FUSED", raising=False)
    else:
        monkeypatch.setenv("C2DST_NA_FUSED", fused)
    assert attention._na_path_of(_fake_cuda(d)) == path


def test_model_na_path(monkeypatch):
    from c2dst.model import C2DST
    from c2dst.nn import attention

    model = C2DST.from_config()
    assert attention.model_na_path(model, "cpu") == "cpu"
    seen = []
    monkeypatch.setattr(attention, "na_path", lambda dev, d: seen.append(d) or "x")
    assert attention.model_na_path(model, "cuda:0") == "x"
    assert seen and max(seen) <= 128
    monkeypatch.setattr(attention, "na_path", lambda dev, d: f"p{d}")
    if len(seen) > 1:
        with pytest.raises(ValueError, match="different paths"):
            attention.model_na_path(model, "cuda:0")

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
