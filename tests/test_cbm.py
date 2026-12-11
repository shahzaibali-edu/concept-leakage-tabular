"""Tests for the concept bottleneck models (src/concept_leakage/cbm.py) and the
pilot script (scripts/run_cbm_leakage.py).

Synthetic problem used below: x has 6 standard-normal features. Concept j is
1[x_j + small noise > 0] for j = 0..3. The target depends on the concepts AND
on x_5, which no concept describes:
    y ~ Bernoulli(sigmoid(1.5 * (c_0 + c_1 - c_2 - c_3) + 2 * x_5))
So x_5 is a bypass: a joint CBM can squeeze it into c_hat (leakage), while an
independent CBM, whose encoder never sees y, has no reason to (given c, the
other features carry no information about y).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import roc_auc_score  # noqa: E402

from concept_leakage import PRESETS, estimate_leakage  # noqa: E402
from concept_leakage.cbm import (  # noqa: E402
    CBMConfig,
    ConceptBottleneckModel,
    FourierFeatures,
    predict_concepts,
    predict_task_proba,
    train_cbm,
)

REPO = Path(__file__).resolve().parents[1]
FAST = dict(hidden=(32, 32), head_hidden=8, fourier_per_scale=0, max_epochs=15, patience=3,
            batch_size=256, lr=3e-3, threads=1)


def make_problem(n: int = 4000, n_classes: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    C = (X[:, :4] + 0.1 * rng.normal(size=(n, 4)) > 0).astype(np.int8)
    score = 1.5 * (C[:, 0] + C[:, 1] - C[:, 2] - C[:, 3]) + 2.0 * X[:, 5]
    if n_classes == 2:
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-score))).astype(np.int64)
    else:
        y = np.digitize(score + rng.logistic(size=n), np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    idx = rng.permutation(n)
    q = n // 5
    splits = {"cbm_train": idx[:2 * q], "cbm_val": idx[2 * q:int(2.5 * q)],
              "probe_train": idx[int(2.5 * q):4 * q], "probe_val": idx[4 * q:int(4.5 * q)],
              "test": idx[int(4.5 * q):]}
    return X, C, y.astype(np.int64), splits


def train(mode: str, lam: float = 1.0, seed: int = 0, y=None, n_classes: int = 2, problem=None, **overrides):
    X, C, y0, s = problem if problem is not None else make_problem(n_classes=n_classes)
    cfg = CBMConfig(mode=mode, concept_weight=lam, seed=seed, **{**FAST, **overrides})
    model, hist = train_cbm(X, C, y0 if y is None else y, s["cbm_train"], s["cbm_val"], [], n_classes, cfg)
    return model, hist, (X, C, y0, s)


# ---------------------------------------------------------------- configuration

def test_invalid_config_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        CBMConfig(mode="sequential")
    with pytest.raises(ValueError, match="concept_weight"):
        CBMConfig(concept_weight=-1.0)


def test_fourier_features_shape_and_switch():
    ff = FourierFeatures(2, n_per_scale=8, scales=(1.0, 4.0, 16.0), seed=0)
    assert ff.out_dim == 2 * 8 * 3
    assert ff(torch.zeros(5, 2)).shape == (5, 48)
    with_ff = ConceptBottleneckModel(6, [4, 5], 4, 2, CBMConfig(fourier_per_scale=8, fourier_scales=(1.0, 4.0)))
    without = ConceptBottleneckModel(6, [4, 5], 4, 2, CBMConfig(fourier_per_scale=0))
    assert with_ff.fourier is not None and with_ff.encoder[0].in_features == 6 + 32
    assert without.fourier is None and without.encoder[0].in_features == 6


# ---------------------------------------------------------------- outputs

@pytest.mark.parametrize("n_classes", [2, 3])
def test_output_shapes_and_ranges(n_classes):
    model, hist, (X, C, y, s) = train("joint", n_classes=n_classes, max_epochs=2)
    c_hat = predict_concepts(model, X)
    proba = predict_task_proba(model, X)
    assert c_hat.shape == C.shape and c_hat.dtype == np.float64
    assert np.all((c_hat >= 0) & (c_hat <= 1))
    assert proba.shape == (len(X), n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    h = hist["joint"]
    assert 1 <= h["best_epoch"] <= h["epochs_run"] <= 2


def test_same_seed_gives_identical_models_and_new_seed_does_not():
    a = predict_concepts(train("joint", seed=3, max_epochs=3)[0], make_problem()[0])
    b = predict_concepts(train("joint", seed=3, max_epochs=3)[0], make_problem()[0])
    c = predict_concepts(train("joint", seed=4, max_epochs=3)[0], make_problem()[0])
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


# ---------------------------------------------------------------- training modes

def test_independent_encoder_never_sees_the_target():
    """Shuffling y must not change an independent CBM's concept predictions at all."""
    problem = make_problem()
    y_shuffled = np.random.default_rng(1).permutation(problem[2])
    m1 = train("independent", problem=problem, max_epochs=4)[0]
    m2 = train("independent", problem=problem, y=y_shuffled, max_epochs=4)[0]
    assert np.array_equal(predict_concepts(m1, problem[0]), predict_concepts(m2, problem[0]))


def test_joint_encoder_does_use_the_target():
    problem = make_problem()
    y_shuffled = np.random.default_rng(1).permutation(problem[2])
    m1 = train("joint", lam=0.1, problem=problem, max_epochs=4)[0]
    m2 = train("joint", lam=0.1, problem=problem, y=y_shuffled, max_epochs=4)[0]
    assert not np.allclose(predict_concepts(m1, problem[0]), predict_concepts(m2, problem[0]))


def test_concepts_are_learned():
    model, _, (X, C, y, s) = train("independent")
    c_hat = predict_concepts(model, X[s["test"]])
    aucs = [roc_auc_score(C[s["test"], j], c_hat[:, j]) for j in range(C.shape[1])]
    assert min(aucs) > 0.95


# ---------------------------------------------------------------- leakage, end to end

def test_joint_cbm_with_small_lambda_leaks_and_independent_does_not():
    problem = make_problem(n=6000)
    X, C, y, s = problem
    judge = PRESETS["default"]
    out = {}
    for name, mode, lam in [("independent", "independent", 0.0), ("joint_small", "joint", 0.01)]:
        model = train(mode, lam=lam, problem=problem, max_epochs=40, patience=5)[0]
        c_hat = predict_concepts(model, X)
        out[name] = estimate_leakage(C, c_hat, y, s["probe_train"], s["probe_val"], s["test"], judge)
    assert abs(out["independent"].leakage) < 0.03
    assert out["joint_small"].leakage > out["independent"].leakage + 0.05
    assert out["joint_small"].ci95_low > 0


# ---------------------------------------------------------------- pilot script

def test_pilot_script_runs_end_to_end(tmp_path):
    from test_us_accidents import fake_accidents

    data = tmp_path / "fake.parquet"
    fake_accidents(n=3000).to_parquet(data)
    config = tmp_path / "tiny.toml"
    config.write_text("""
name = "tiny"
[data]
path = "unused"
target = "High_Severity"
split = "stratified"
concepts = "default"
subsample = 0
[seeds]
values = [0]
[cbm]
hidden = [16]
head_hidden = 4
fourier_per_scale = 4
fourier_scales = [1.0]
batch_size = 256
max_epochs = 2
patience = 1
[judges]
presets = ["tabular", "default"]
hard_concepts = true
[[variant]]
name = "base"
extra_inputs = []
lambdas = [0.1, 1]
independent = true
[[variant]]
name = "distance"
extra_inputs = ["Distance(mi)"]
lambdas = [1]
independent = false
""")
    out = tmp_path / "results"
    proc = subprocess.run([sys.executable, str(REPO / "scripts" / "run_cbm_leakage.py"), "--config", str(config),
                           "--data", str(data), "--out-dir", str(out), "--jobs", "1"],
                          capture_output=True, text=True, cwd=REPO, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    run_dirs = list((out / "tiny").iterdir())
    assert len(run_dirs) == 1
    files = {p.name for p in run_dirs[0].iterdir()}
    assert {"runs.csv", "summary.csv", "concept_auc.csv", "config.toml", "provenance.json",
            "leakage_vs_lambda.png"} <= files

    import pandas as pd
    runs = pd.read_csv(run_dirs[0] / "runs.csv")
    assert len(runs) == (3 + 1) * 2                      # 4 CBMs x 2 judges
    assert runs.loc[runs.judge == "tabular", "leakage_hard"].notna().all()
    assert runs.loc[runs.judge == "default", "leakage_hard"].isna().all()   # hard c_hat: primary judge only
    assert runs["ceiling"].notna().all()
    summary = pd.read_csv(run_dirs[0] / "summary.csv")
    assert len(summary) == 4 * 2                         # one row per run type and judge
    assert (summary["n_seeds"] == 1).all()
