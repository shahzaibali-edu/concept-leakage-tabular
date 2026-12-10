"""Tests for the paper's synthetic data (src/concept_leakage/synthetic.py) and the
replica of the authors' temperature fitting (calibration.fit_temperature_authors_lbfgs).
"""

import numpy as np
import pytest

from concept_leakage import JudgeConfig
from concept_leakage.calibration import fit_temperature, fit_temperature_authors_lbfgs, mean_nll
from concept_leakage.synthetic import (
    authors_validation_grid,
    generate_paper_data,
    make_paper_dataset,
    paper_b_values,
    paper_split,
)

# ------------------------------------------------------------ exact replication

def test_generator_matches_authors_fingerprint():
    """Fingerprint computed by running the authors' generate_synthetic_data_leakage
    (commit ff47d5a) with n=200, d=60, k=5, J=5, b=20, l=0, noise=0.5, seed=1.
    If this fails, our datasets no longer match theirs."""
    X, c, c_hat, y = generate_paper_data(200, 60, 5, 5, 20, 0, 0.5, seed=1)
    assert X.sum() == pytest.approx(100.3152049304824, rel=1e-9)
    np.testing.assert_allclose(X[0, :3], [1.1485856216352068, -0.4325771085263309, -0.37347382765667075], rtol=1e-9)
    assert int(c.sum()) == 481
    assert c[:3].tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 1, 0], [0, 1, 1, 1, 0]]
    assert c_hat.sum() == pytest.approx(475.30580672695646, rel=1e-9)
    assert np.bincount(y, minlength=5).tolist() == [1, 7, 6, 22, 164]
    assert y[:10].tolist() == [4, 4, 4, 4, 3, 4, 4, 4, 4, 4]


def test_authors_seed_sequence_matches_their_results_csv():
    """The authors' CSV stores the mean of the 5 seeds per configuration. These three
    means are copied from their CSV (n=10000, d=500, k=50, noise=0.5, XGBoost)."""
    grid = authors_validation_grid()
    assert len(grid) == 2160
    expected_mean_seed = {51: 447458.0, 64: 299289.2, 78: 308899.4}
    for g in grid:
        if (g["n"], g["d"], g["k"], g["noise"], g["model_type"]) == (10000, 500, 50, 0.5, "xgboost") \
                and g["b"] in expected_mean_seed:
            assert np.mean(g["seeds"]) == pytest.approx(expected_mean_seed[g["b"]])


def test_b_grid_matches_authors():
    b = paper_b_values(500, 50, 0, 30)
    assert len(b) == 30
    assert b[:5] == [51, 64, 78, 92, 105] and b[-1] == 449


# ------------------------------------------------------------ generator properties

def test_generated_data_has_expected_shapes_and_ranges():
    X, c, c_hat, y = generate_paper_data(300, 40, 6, 4, 15, 0, 0.5, seed=3)
    assert X.shape == (300, 40) and c.shape == (300, 6) and c_hat.shape == (300, 6) and y.shape == (300,)
    assert set(np.unique(c)) <= {0, 1}
    assert (c_hat > 0).all() and (c_hat < 1).all()
    assert set(np.unique(y)) <= {0, 1, 2, 3}


def test_same_seed_same_data_different_seed_different_data():
    a = generate_paper_data(100, 30, 4, 3, 10, 0, 0.5, seed=5)
    b = generate_paper_data(100, 30, 4, 3, 10, 0, 0.5, seed=5)
    c = generate_paper_data(100, 30, 4, 3, 10, 0, 0.5, seed=6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_split_is_70_15_15_and_disjoint():
    tr, va, te = paper_split(1000, seed=0)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)
    assert len(np.unique(np.concatenate([tr, va, te]))) == 1000


def test_dataset_has_every_class_in_training():
    ds = make_paper_dataset(500, 40, 5, 5, 15, 0, 0.5, seed=11)
    assert len(np.unique(ds.y[ds.train_idx])) == 5
    assert ds.seed_used >= ds.seed


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        generate_paper_data(100, 30, 4, 3, 40, 0, 0.5, seed=0)    # b > d


# ------------------------------------------------------------ authors' calibration replica

def _overconfident_logits(seed=0, n=3000, true_t=1.8):
    rng = np.random.default_rng(seed)
    z = rng.normal(scale=3.0, size=(n, 5))
    p = np.exp(z / true_t)
    p /= p.sum(axis=1, keepdims=True)
    y = (p.cumsum(axis=1) > rng.uniform(size=(n, 1))).argmax(axis=1)
    return z, y


def test_authors_lbfgs_moves_towards_but_stops_short_of_the_optimum():
    """With lr=0.01 and 50 iterations, the authors' routine only partly calibrates."""
    z, y = _overconfident_logits()
    t_opt = fit_temperature(z, y)
    t_authors = fit_temperature_authors_lbfgs(z, y)
    assert 1.0 < t_authors < t_opt
    assert mean_nll(z, y, t_opt) < mean_nll(z, y, t_authors) < mean_nll(z, y, 1.0)


def test_lbfgs_replica_converges_with_a_full_step_size():
    """Sanity check of the L-BFGS logic: with lr=1 it must reach the true optimum."""
    z, y = _overconfident_logits(seed=1)
    assert fit_temperature_authors_lbfgs(z, y, lr=1.0, max_iter=200) == pytest.approx(fit_temperature(z, y), rel=1e-3)


def test_lbfgs_replica_matches_pytorch_if_available():
    """Direct check against torch.optim.LBFGS. Skipped until PyTorch is installed."""
    torch = pytest.importorskip("torch")
    z, y = _overconfident_logits(seed=2)
    t = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    opt = torch.optim.LBFGS([t], lr=0.01, max_iter=50)
    zt, yt = torch.tensor(z, dtype=torch.float64), torch.tensor(y)
    loss_fn = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(zt / t, yt)
        loss.backward()
        return loss

    opt.step(closure)
    assert fit_temperature_authors_lbfgs(z, y) == pytest.approx(float(t.item()), rel=1e-6)


def test_unknown_calibration_method_is_rejected():
    with pytest.raises(ValueError):
        JudgeConfig(calibration="banana")
