"""Fused neighborhood attention (c2dst.nn.na_fused) against the padded path.

Runs where the fused op does: CUDA with compute capability >= 7.5 and Triton, unless
C2DST_NA_TRITON=0 (skipped otherwise).  ``python tests/test_na_fused.py``
prints the error tables and runs the reference checks; ``pytest tests/test_na_fused.py``
asserts the fp32 and fp16 tolerances and that the fused op is the one that ran.
"""
import os
import re
import sys

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:  # plain ``python tests/test_na_fused.py``
    class _Mark:
        def __getattr__(self, name):
            return lambda *a, **k: (lambda f: f)

    class pytest:  # noqa: N801
        mark = _Mark()
        param = staticmethod(lambda value, marks=(): value)

from c2dst.nn import na_fused
from c2dst.nn.attention import NAttn1DDecayRpbv1, NAttn2DDecayRpbv1

# the op's own rule, so that a GPU where the modules take another path skips
CUDA = torch.cuda.is_available() and na_fused.available(torch.empty(1, 1, device="cuda"))
pytestmark = pytest.mark.skipif(not CUDA, reason="needs CUDA with compute capability >= 7.5, "
                                                 "Triton and C2DST_NA_TRITON not 0")


def _bf16_compiles():
    """Triton 3.0.0, 3.1.0 and 3.2.0 emit bf16 instructions that ptxas refuses below sm80;
    3.3.1 is the oldest version that was run and does not."""
    if not CUDA or torch.cuda.get_device_capability()[0] >= 8:
        return True
    import triton

    release = re.match(r"\d+(\.\d+)*", triton.__version__).group()  # without .dev..., +git...
    return tuple(int(n) for n in release.split(".")) >= (3, 3, 1)


BF16 = _bf16_compiles()
BF16_REASON = "bf16 on a GPU older than sm80 needs Triton >= 3.3.1"
needs_bf16 = pytest.mark.skipif(not BF16, reason=BF16_REASON)
BF16_DTYPE = pytest.param(torch.bfloat16, marks=needs_bf16)

FP32_RTOL = 1e-5  # max |a - b| / max |b| per tensor
FP16_RTOL = 3e-3  # fp16 autocast; measured worst 9.4e-4 on a TITAN RTX (fp16 eps 9.8e-4)
BF16_RTOL = 2e-2  # bf16 autocast; measured worst 7.0e-3 on an RTX 2080 Ti, sm75 (bf16 eps 7.8e-3)


class _Path:
    def __init__(self, fused):
        self.v = "1" if fused else "0"

    def __enter__(self):
        self.old = os.environ.get("C2DST_NA_FUSED")
        os.environ["C2DST_NA_FUSED"] = self.v

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop("C2DST_NA_FUSED", None)
        else:
            os.environ["C2DST_NA_FUSED"] = self.old


def _module(kind, dim, heads, K, seed=0):
    torch.manual_seed(seed)
    m = (NAttn2DDecayRpbv1 if kind == "2d" else NAttn1DDecayRpbv1)(dim, heads, K).cuda()
    with torch.no_grad():  # larger than the init so that rpb / rpe matter
        m.rpb.normal_(0, 0.5)
        m.rpe.normal_(0, 0.3)
    return m


class _Spy:
    """Counts calls of na_fused.na1d_fused / na2d_fused made by the attention modules."""

    def __init__(self):
        self.calls = 0

    def __enter__(self):
        self.orig = (na_fused.na1d_fused, na_fused.na2d_fused)

        def wrap(f):
            def g(*a, **k):
                self.calls += 1
                return f(*a, **k)
            return g

        na_fused.na1d_fused, na_fused.na2d_fused = (wrap(f) for f in self.orig)
        return self

    def __exit__(self, *a):
        na_fused.na1d_fused, na_fused.na2d_fused = self.orig


def _run(m, x, fused, amp):
    """amp: False (fp32), True / torch.float16 or torch.bfloat16 (autocast dtype)."""
    dtype = torch.float16 if amp is True else amp
    m.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    with _Path(fused), _Spy() as spy, \
            torch.autocast("cuda", dtype=dtype or torch.float16, enabled=bool(amp)):
        y = m(x)
    assert spy.calls == (1 if fused else 0), (fused, spy.calls)
    g = torch.randn(y.shape, generator=torch.Generator("cuda").manual_seed(1),
                    dtype=y.dtype, device=y.device)  # randn_like(generator=) needs a newer torch
    (y.float() * g.float()).sum().backward()
    out = {"out": y.detach().float(), "dx": x.grad.float()}
    for n, p in m.named_parameters():
        out["d" + n] = p.grad.float()
    return out


def _errs(a, b):
    res = {}
    for n in b:
        d = (a[n] - b[n]).abs().max().item()
        res[n] = (d, d / max(b[n].abs().max().item(), 1e-30))
    return res


CASES = [
    # kind, dim, heads, K, input shape
    ("2d", 48, 2, 7, (2, 40, 30, 48)),
    ("2d", 72, 3, 7, (2, 40, 20, 72)),
    ("2d", 192, 8, 7, (2, 40, 10, 192)),
    ("2d", 48, 2, 7, (2, 5, 3, 48)),
    ("2d", 48, 2, (5, 3), (2, 9, 4, 48)),
    ("1d", 144, 9, 31, (2, 60, 144)),
    ("1d", 144, 9, 31, (2, 16, 144)),
    ("1d", 144, 9, 31, (2, 15, 144)),
    ("1d", 144, 9, 31, (2, 7, 144)),   # shorter than K//2
    ("2d", 48, 2, 7, (2, 2, 1, 48)),
]


def compare_module(case, amp):
    kind, dim, heads, K, shape = case
    m = _module(kind, dim, heads, K)
    x = torch.randn(shape, device="cuda")
    ref = _run(m, x, fused=False, amp=amp)
    new = _run(m, x, fused=True, amp=amp)
    return _errs(new, ref)


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[4]}")
def test_module_fp32(case):
    torch.backends.cuda.matmul.allow_tf32 = False
    for name, (_, rel) in compare_module(case, amp=False).items():
        assert rel < FP32_RTOL, (case, name, rel)


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[4]}")
def test_module_fp16(case):
    torch.backends.cuda.matmul.allow_tf32 = False
    for name, (_, rel) in compare_module(case, amp=True).items():
        assert rel < FP16_RTOL, (case, name, rel)


@needs_bf16
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[4]}")
def test_module_bf16(case):
    torch.backends.cuda.matmul.allow_tf32 = False
    for name, (_, rel) in compare_module(case, amp=torch.bfloat16).items():
        assert rel < BF16_RTOL, (case, name, rel)


def _reference_2d(q, k, v, rpb, rpe, Kh, Kw):
    """Direct unpadded definition, any H, W (fp64)."""
    B, nh, H, W, D = q.shape
    Ph, Pw = Kh // 2, Kw // 2
    out = torch.zeros_like(q)
    hh = torch.arange(H, device=q.device)
    ww = torch.arange(W, device=q.device)
    logits, vals = [], []
    for th in range(Kh):
        for tw in range(Kw):
            kh, kw = hh + th - Ph, ww + tw - Pw
            okh, okw = (kh >= 0) & (kh < H), (kw >= 0) & (kw < W)
            ok = okh[:, None] & okw[None, :]
            ks = k[:, :, kh.clamp(0, H - 1)][:, :, :, kw.clamp(0, W - 1)]
            vs = v[:, :, kh.clamp(0, H - 1)][:, :, :, kw.clamp(0, W - 1)]
            s = (q * ks).sum(-1) + rpb[:, th + Kh - 1 - Ph, tw + Kw - 1 - Pw].view(1, nh, 1, 1)
            logits.append(s.masked_fill(~ok, float("-inf")))
            vals.append(vs + rpe[:, th * Kw + tw].view(1, nh, 1, 1, D))
    p = torch.stack(logits, -1).softmax(-1)
    for t, vs in enumerate(vals):
        out = out + p[..., t, None] * vs
    return out


def _close(a, b, name):
    """fp32 result vs fp64 reference: max abs error relative to max |reference|
    (absolute when the reference is all zero, e.g. drpb of a 1x1 grid)."""
    err = (a.double() - b).abs().max().item()
    scale = b.abs().max().item()
    assert err <= FP32_RTOL * scale or err < 1e-6, (name, err, scale)


@pytest.mark.parametrize("hw", [(2, 3), (1, 1), (6, 13), (3, 40)])
def test_small_grids_vs_reference(hw):
    """Grids smaller than the kernel, against the direct definition."""
    H, W = hw
    torch.manual_seed(0)
    B, nh, D, K = 2, 3, 24, 7
    q, k, v = (torch.randn(B, nh, H, W, D, device="cuda", dtype=torch.float64) for _ in range(3))
    rpb = torch.randn(nh, 2 * K - 1, 2 * K - 1, device="cuda", dtype=torch.float64)
    rpe = torch.randn(nh, K * K, D, device="cuda", dtype=torch.float64)
    ts = [t.float().requires_grad_(True) for t in (q, k, v, rpb, rpe)]
    tr = [t.clone().requires_grad_(True) for t in (q, k, v, rpb, rpe)]
    y = na_fused.na2d_fused(*ts, K)
    r = _reference_2d(*tr, K, K)
    g = torch.randn_like(r)
    (y.double() * g).sum().backward()
    (r * g).sum().backward()
    _close(y, r, "out")
    for n, a, b in zip(("dq", "dk", "dv", "drpb", "drpe"), ts, tr):
        _close(a.grad, b.grad, n)


@pytest.mark.parametrize("L", [1, 7, 20])
def test_1d_small_vs_reference(L):
    torch.manual_seed(0)
    B, nh, D, K = 2, 9, 16, 31
    q, k, v = (torch.randn(B, nh, L, D, device="cuda", dtype=torch.float64) for _ in range(3))
    rpb = torch.randn(nh, 2 * K - 1, device="cuda", dtype=torch.float64)
    rpe = torch.randn(nh, K, D, device="cuda", dtype=torch.float64)
    ts = [t.float().requires_grad_(True) for t in (q, k, v, rpb, rpe)]
    tr = [t.clone().requires_grad_(True) for t in (q, k, v, rpb, rpe)]
    y = na_fused.na1d_fused(*ts, K)
    r = _reference_2d(tr[0][:, :, None], tr[1][:, :, None], tr[2][:, :, None],
                      tr[3][:, None], tr[4], 1, K)[:, :, 0]
    g = torch.randn_like(r)
    (y.double() * g).sum().backward()
    (r * g).sum().backward()
    _close(y, r, "out")
    for n, a, b in zip(("dq", "dk", "dv", "drpb", "drpe"), ts, tr):
        _close(a.grad, b.grad, n)


@pytest.mark.parametrize("dtype", [torch.float16, BF16_DTYPE], ids=["fp16", "bf16"])
@pytest.mark.parametrize("kind", ["1d", "2d"])
def test_logit_gradients_when_the_output_rounds(kind, dtype):
    """Two keys with weights 0.5 and values 1, 1 + eps: the output 1 + eps / 2 rounds to 1, but
    the logit gradients of the first query are still -eps / 4, +eps / 4 (their sum is 0)."""
    eps, K = torch.finfo(dtype).eps, 3
    zero = torch.zeros(1, 1, 2, 1, device="cuda")
    v = torch.tensor([1.0, 1.0 + eps], device="cuda").view(1, 1, 2, 1)
    g = torch.tensor([1.0, 0.0], device="cuda").view(1, 1, 2, 1)  # dO of the first query only

    def grads(dt, fused):
        q, k = (zero.to(dt).requires_grad_(True) for _ in range(2))
        shape = (1, 2 * K - 1) if kind == "1d" else (1, 2 * K - 1, 2 * K - 1)
        rpb = torch.zeros(shape, device="cuda", requires_grad=True)
        rpe = torch.zeros(1, K if kind == "1d" else K * K, 1, device="cuda")
        if fused and kind == "1d":
            y = na_fused.na1d_fused(q, k, v.to(dt), rpb, rpe, K)
        elif fused:
            y = na_fused.na2d_fused(q[:, :, None], k[:, :, None], v.to(dt)[:, :, None], rpb, rpe,
                                    K)[:, :, 0]
        else:
            y = _reference_2d(q[:, :, None], k[:, :, None], v[:, :, None],
                              rpb.view(1, -1, 2 * K - 1), rpe, 1 if kind == "1d" else K, K)[:, :, 0]
        y.backward(g.to(y.dtype))
        return y.detach(), rpb.grad.view(-1, 2 * K - 1)[0 if kind == "1d" else K - 1]

    y, got = grads(dtype, fused=True)
    assert y.flatten()[0].item() == 1.0  # rounded
    want = torch.zeros(2 * K - 1, device="cuda")
    want[K - 1], want[K] = -eps / 4, eps / 4
    torch.testing.assert_close(grads(torch.float32, fused=False)[1], want, rtol=1e-3, atol=0)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, BF16_DTYPE],
                         ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("centre,v0,v1,g0", [
    (-200.0, (8192.0, 0.0), (0.0, 1.0), (8192.0, 1.0)),
    (-21.0, (1.0, 0.0), (0.0, 2.0 ** -11), (32768.0, 1.0))], ids=["p=0", "p=8e-10"])
@pytest.mark.parametrize("kind", ["1d", "2d"])
def test_logit_gradients_with_a_large_value_of_no_weight(kind, centre, v0, v1, g0, dtype):
    """Length 2, K = 3: the first query's own key has a value of large gradient product and
    (almost) no weight; its other key has weight 1.  The product must not enter as a
    baseline: the gradients of the other terms are smaller than its fp32 rounding."""
    K = 3

    def grads(dt, fused):
        shape = (1, 1, 2, 2) if kind == "1d" else (1, 1, 1, 2, 2)
        q, k = (torch.zeros(shape, device="cuda", dtype=dt) for _ in range(2))
        k[..., 1, 1] = 1.0  # q = 0: the logits stay, dq of the first query is ds of that key
        v = torch.tensor([v0, v1], device="cuda", dtype=dt).view(shape)
        g = torch.tensor([g0, (0.0, 0.0)], device="cuda", dtype=dt).view(shape)
        pt = dt if dt == torch.float64 else torch.float32
        rpb = torch.zeros((1, 5) if kind == "1d" else (1, 5, 5), device="cuda", dtype=pt)
        rpb[(0, 2) if kind == "1d" else (0, 2, 2)] = centre
        rpe = torch.zeros(1, K if kind == "1d" else K * K, 2, device="cuda", dtype=pt)
        xs = [t.requires_grad_(True) for t in (q, k, v, rpb, rpe)]
        if fused:
            y = (na_fused.na1d_fused if kind == "1d" else na_fused.na2d_fused)(*xs, K)
        elif kind == "2d":
            y = _reference_2d(*xs, K, K)
        else:
            y = _reference_2d(*(x[:, :, None] for x in xs[:3]), rpb[:, None], rpe, 1, K)[:, :, 0]
        y.backward(g)
        return [x.grad.double().flatten() for x in xs]

    tol = max(4 * torch.finfo(dtype).eps, 1e-5)
    atol = 1e-6 * v1[1] * g0[1]  # fp32 rounding of <dO, out>
    for name, a, r in zip(("dq", "dk", "dv", "drpb", "drpe"), grads(dtype, True),
                          grads(torch.float64, False)):
        assert (a - r).abs().max() <= tol * r.abs().max() + atol, (name, a, r)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, BF16_DTYPE],
                         ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("grid,K", [((40, 20), 7), ((1, 60), 31)], ids=["2d", "1d"])
def test_backward_against_fp64_and_repeated(grid, K, dtype):
    """drpb (fp32) has no error of the input dtype and sums to 0 per head (the logit gradients
    of every query do); a second backward gives the same bits."""
    (H, W), Kh, B, nh, D = grid, K if grid[0] > 1 else 1, 2, 3, 16
    torch.manual_seed(0)
    q, k, v, g = (torch.randn(B, nh, H, W, D, device="cuda").to(dtype) for _ in range(4))
    ts = [q * D ** -0.5, k, v, torch.randn(nh, 2 * Kh - 1, 2 * K - 1, device="cuda") * 0.5,
          torch.randn(nh, Kh * K, D, device="cuda") * 0.3]

    def run():
        xs = [t.clone().requires_grad_(True) for t in ts]
        if H > 1:
            na_fused.na2d_fused(*xs, K).backward(g)
        else:
            na_fused.na1d_fused(*(x[:, :, 0] for x in xs[:3]), xs[3][:, 0], xs[4],
                                K).backward(g[:, :, 0])
        return [x.grad for x in xs]

    grads = run()
    ref = [t.double().requires_grad_(True) for t in ts]
    _reference_2d(*ref, Kh, K).backward(g.double())
    tol = 4 * torch.finfo(dtype).eps if dtype != torch.float32 else FP32_RTOL
    for name, a, r in zip(("dq", "dk", "dv", "drpb", "drpe"), grads, ref):
        err = (a.double() - r.grad).abs().max() / r.grad.abs().max()
        assert err < (FP32_RTOL if name in ("drpb", "drpe") else tol), (name, err.item())
    drpb = grads[3].double()
    assert (drpb.sum((1, 2)).abs() < 2e-5 * drpb.abs().amax((1, 2))).all()
    assert all(torch.equal(a, b) for a, b in zip(grads, run()))


def test_head_dim_128():
    torch.manual_seed(0)
    B, nh, H, W, D, K = 1, 2, 9, 11, 128, 7
    t = [torch.randn(B, nh, H, W, D, device="cuda", dtype=torch.float64) for _ in range(3)]
    rpb = torch.randn(nh, 2 * K - 1, 2 * K - 1, device="cuda", dtype=torch.float64)
    rpe = torch.randn(nh, K * K, D, device="cuda", dtype=torch.float64)
    y = na_fused.na2d_fused(*[x.float() for x in t], rpb.float(), rpe.float(), K)
    r = _reference_2d(*t, rpb, rpe, K, K)
    _close(y, r, "out")


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name())
    for amp in (False, True, torch.bfloat16):
        label = {False: "fp32", True: "fp16 autocast"}.get(amp, "bf16 autocast")
        if amp is torch.bfloat16 and not BF16:
            print(f"\n== module, {label}: skipped ({BF16_REASON})")
            continue
        print(f"\n== module, {label}: max abs err / max rel err "
              "(max|fused - padded| / max|padded|)")
        for case in CASES:
            e = compare_module(case, amp)
            worst = max(r for _, r in e.values())
            cells = "  ".join(f"{n}={a:.1e}/{r:.1e}" for n, (a, r) in e.items())
            print(f"{case[0]} K={case[3]} x={case[4]}: worst rel {worst:.2e}\n    {cells}")
    for hw in [(2, 3), (1, 1), (6, 13), (3, 40)]:
        test_small_grids_vs_reference(hw)
    for L in (1, 7, 20):
        test_1d_small_vs_reference(L)
    test_head_dim_128()
    print("\nsmall grids (2D and 1D) vs fp64 reference and D=128: ok")


if __name__ == "__main__":
    sys.exit(main())
