"""The scoring scripts of recipes/espnet/local (cosine, AS-Norm, QMF, EER / minDCF), run as
stage 3 of run_c2dst.sh does, against values computed here from the definitions in
docs/training_and_scoring.md.  CPU; needs ESPnet, scikit-learn and soundfile."""
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("espnet2")
soundfile = pytest.importorskip("soundfile")
LogisticRegression = pytest.importorskip("sklearn.linear_model").LogisticRegression

LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "recipes", "espnet", "local")
TOP_K, DIM = 5, 16


def _script(name, *args):
    subprocess.run([sys.executable, os.path.join(LOCAL, name), *map(str, args)], check=True,
                   stdout=subprocess.DEVNULL)


def _scores(path):
    """[(trial, score, label)] of a score file."""
    with open(path) as f:
        rows = [line.split() for line in f]
    return [r[0] for r in rows], np.array([float(r[1]) for r in rows]), [int(r[2]) for r in rows]


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class _Set:
    """Utterances with embeddings, wavs and trials in the files the scripts read."""

    def __init__(self, folder, seed, n_utt, n_trial):
        rng = np.random.default_rng(seed)
        self.dir, self.utts = folder, [f"id{seed}-{i:02d}" for i in range(n_utt)]
        folder.mkdir()
        spk = rng.standard_normal((4, DIM))
        self.emb = {u: ((spk[i % 4] + rng.standard_normal(DIM)) * rng.uniform(1, 9)).astype("f4")
                    for i, u in enumerate(self.utts)}
        np.savez(folder / "emb.npz", **self.emb)
        # below 2 s, above 40 s and between; 1 kHz keeps the files small
        self.dur = {u: [0.5, 3.0, 7.25, 47.0, 20.0][rng.integers(5)] for u in self.utts}
        for u, d in self.dur.items():
            soundfile.write(folder / f"{u}.wav", np.zeros(int(d * 1000), dtype="i2"), 1000)
        pairs = [(a, b) for a in range(n_utt) for b in range(n_utt) if a != b]
        self.pairs = [pairs[i] for i in rng.permutation(len(pairs))[:n_trial]]
        self.labels = [int(a % 4 == b % 4) for a, b in self.pairs]
        self.pairs = [(self.utts[a], self.utts[b]) for a, b in self.pairs]
        with open(folder / "label", "w") as lab, open(folder / "1.scp", "w") as s1, \
                open(folder / "2.scp", "w") as s2:
            for (a, b), y in zip(self.pairs, self.labels):
                lab.write(f"{a}*{b} {y}\n")
                s1.write(f"{a}*{b} {folder}/{a}.wav\n")
                s2.write(f"{a}*{b} {folder}/{b}.wav\n")

    def cosine(self):
        return np.array([_unit(self.emb[a].astype("f8")) @ _unit(self.emb[b].astype("f8"))
                         for a, b in self.pairs])

    def as_norm(self, cohort):
        """Mean of the enrolment- and test-side z-scores over the TOP_K closest speakers."""
        def side(u):
            top = np.sort(cohort @ _unit(self.emb[u].astype("f8")))[-TOP_K:]
            return top.mean(), top.std(ddof=1)

        out = []
        for (a, b), s in zip(self.pairs, self.cosine()):
            (ma, sa), (mb, sb) = side(a), side(b)
            out.append(((s - ma) / sa + (s - mb) / sb) / 2)
        return np.array(out)

    def features(self, scores):
        """score, ln durations in [2, 40] s, L1 and L2 norms; larger value of the pair first."""
        rows = []
        for (a, b), s in zip(self.pairs, scores):
            row = [s]
            for f in (lambda u: np.log(min(max(self.dur[u], 2.0), 40.0)),
                      lambda u: np.abs(self.emb[u]).sum(),
                      lambda u: np.sqrt((self.emb[u] ** 2).sum())):
                row += sorted((f(a), f(b)), reverse=True)
            rows.append(row)
        return np.array(rows, dtype="f4")


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """Stage 3's order: cosine and AS-Norm of the QMF trials and of the test set, then QMF."""
    tmp = tmp_path_factory.mktemp("scoring")
    train, test = _Set(tmp / "qmf", 1, 24, 200), _Set(tmp / "test", 2, 16, 120)
    rng = np.random.default_rng(3)
    cohort = {f"c{s:02d}-{i}": (rng.standard_normal(DIM) * 3).astype("f4")
              for s in range(12) for i in range(3)}
    np.savez(tmp / "cohort.npz", **cohort)
    (tmp / "utt2spk").write_text("".join(f"{u} {u[:3]}\n" for u in cohort))
    (tmp / "conf.yaml").write_text(f"average_spk: true\nadaptive_cohort_size: {TOP_K}\n")
    for s in (train, test):
        _script("spk_calculate_scores_from_embeddings.py", s.dir / "emb.npz", s.dir / "label",
                s.dir / "raw")
        _script("spk_apply_score_norm.py", s.dir / "raw", s.dir / "emb.npz", tmp / "cohort.npz",
                tmp / "utt2spk", s.dir / "norm", tmp / "conf.yaml", 0)
    _script("spk_apply_qmf_func.py", *(train.dir / f for f in ("1.scp", "2.scp", "norm", "emb.npz")),
            *(test.dir / f for f in ("1.scp", "2.scp", "norm", "emb.npz")), test.dir / "qmf")
    # one vector per speaker: the mean of its unit-length embeddings (not normalised again)
    spks = sorted({u[:3] for u in cohort})
    centres = np.stack([np.mean([_unit(v.astype("f8")) for u, v in cohort.items()
                                 if u[:3] == s], axis=0) for s in spks])
    return train, test, centres


def _check(path, s, want, rtol):
    trials, got, labels = _scores(path)
    assert trials == [f"{a}*{b}" for a, b in s.pairs] and labels == s.labels
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol)


def test_cosine(scored):
    for s in scored[:2]:
        _check(s.dir / "raw", s, s.cosine(), 1e-6)


def test_as_norm(scored):
    for s in scored[:2]:
        _check(s.dir / "norm", s, s.as_norm(scored[2]), 1e-4)


def test_qmf(scored):
    train, test, cohort = scored
    assert len(set(train.labels)) == 2
    lr = LogisticRegression(random_state=0, solver="lbfgs", max_iter=1000)
    lr.fit(train.features(train.as_norm(cohort)), train.labels)
    want = lr.predict_proba(test.features(test.as_norm(cohort)))[:, 1]
    assert want.std() > 0.01
    _check(test.dir / "qmf", test, want, 1e-3)


def _metrics(tmp_path, targets, nontargets):
    with open(tmp_path / "scores", "w") as f:
        for i, (s, y) in enumerate([(s, 1) for s in targets] + [(s, 0) for s in nontargets]):
            f.write(f"a{i}*b{i} {s} {y}\n")
    _script("calculate_eer_mindcf.py", tmp_path / "scores", tmp_path / "metrics")
    eer, dcf = (tmp_path / "metrics").read_text().splitlines()[-1].split(", ")
    return float(eer.split()[1]), float(dcf.split()[1])


def test_eer_min_dcf_by_hand(tmp_path):
    """4 targets, 40 non-targets.  EER: at a threshold of 0.31, 1 of 4 targets is below and 10
    of 40 non-targets are above.  minDCF (P_target 0.01) = min(FNR + 99 FPR) = 0.75 with no
    non-target accepted; P_target 0.05 would give 0.25 + 19 / 40 = 0.725."""
    targets = [0.9, 0.7, 0.6, 0.1]
    nontargets = [0.8] + [0.4 + i / 1000 for i in range(9)] + [0.2 + i / 1000 for i in range(30)]
    eer, dcf = _metrics(tmp_path, targets, nontargets)
    assert eer == pytest.approx(25.0) and dcf == pytest.approx(0.75)


def test_eer_min_dcf_by_search(tmp_path):
    """400 targets and 400 non-targets against a search over all thresholds."""
    rng = np.random.default_rng(0)
    tar, non = rng.normal(3, 1, 400), rng.normal(0, 1, 400)
    points = [((tar < t).mean(), (non >= t).mean()) for t in [*tar, *non, np.inf]]
    eer, dcf = _metrics(tmp_path, tar, non)
    fnr, fpr = min(points, key=lambda p: abs(p[0] - p[1]))
    assert eer == pytest.approx(100 * max(fnr, fpr), abs=100 / 400)  # one trial
    assert dcf == pytest.approx(min(m + 99 * f for m, f in points))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
