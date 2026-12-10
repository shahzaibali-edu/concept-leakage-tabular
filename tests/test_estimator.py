"""Tests for the leakage estimator (src/concept_leakage/estimator.py).

Each test uses a toy problem from conftest.py where the true answer is known.
Thresholds were set from 50 random seeds per scenario (notes/research_log.md,
2026-12-09) with a wide safety margin, so the tests should not fail by chance.
"""

from dataclasses import replace

import numpy as np
import pytest

from concept_leakage import PRESETS, JudgeConfig, estimate_leakage


def _run(problem, config=None):
    return estimate_leakage(
        problem["c"], problem["c_hat"], problem["y"],
        problem["train_idx"], problem["val_idx"], problem["test_idx"],
        config,
    )


# ---------------------------------------------------------------- no leakage

def test_copy_of_true_concepts_gives_zero(toy_problem):
    """c_hat = c adds no information, so judge A cannot beat judge B."""
    r = _run(toy_problem(mode="copy"))
    assert abs(r.leakage) < 1e-3


@pytest.mark.parametrize("mode", ["noise", "noisy_c"])
def test_no_extra_information_gives_near_zero(toy_problem, mode):
    """c_hat carries nothing about y beyond c. Small negative values are the
    known finite-sample bias (judge A pays a small price for extra columns)."""
    r = _run(toy_problem(mode=mode, seed=1))
    assert -0.04 < r.leakage < 0.02


# ---------------------------------------------------------------- leakage

def test_hidden_information_is_detected(toy_problem):
    """c_hat secretly carries h, which helps predict y: leakage must be clearly
    positive and its 95% interval must exclude zero."""
    r = _run(toy_problem(mode="leak", alpha=1.0, seed=2))
    assert r.leakage > 0.06
    assert r.ci95_low > 0


def test_more_hidden_information_gives_bigger_estimate(toy_problem):
    """The same check the paper uses: more leakage -> larger measured value."""
    weak = _run(toy_problem(mode="leak", alpha=0.3, seed=3))
    strong = _run(toy_problem(mode="leak", alpha=1.5, seed=3))
    assert strong.leakage > weak.leakage + 0.03


def test_multiclass_target_works(toy_problem):
    r = _run(toy_problem(mode="leak", alpha=1.5, n_classes=3, seed=4))
    assert r.n_classes == 3
    assert r.leakage > 0.05


# ---------------------------------------------------------------- sanity of outputs

def test_both_judges_beat_the_class_prior(toy_problem):
    r = _run(toy_problem(mode="leak", alpha=1.0, seed=5))
    assert r.nll_b < r.nll_prior
    assert r.nll_a < r.nll_prior
    assert r.leakage == pytest.approx(r.nll_b - r.nll_a)


def test_same_seed_gives_identical_result(toy_problem):
    p = toy_problem(mode="leak", seed=6)
    assert _run(p, JudgeConfig(seed=7)).leakage == _run(p, JudgeConfig(seed=7)).leakage


def test_boolean_masks_and_index_arrays_agree(toy_problem):
    p = toy_problem(mode="leak", seed=8)
    n = len(p["y"])
    masks = {}
    for name in ("train_idx", "val_idx", "test_idx"):
        m = np.zeros(n, dtype=bool)
        m[p[name]] = True
        masks[name] = m
    r_idx = _run(p)
    r_mask = _run({**p, **masks})
    # Masks visit rows in sorted order, index arrays in shuffled order. Tree
    # building can differ in floating-point detail, so allow a tiny tolerance.
    assert r_mask.leakage == pytest.approx(r_idx.leakage, abs=0.02)


def test_result_flattens_to_a_csv_row(toy_problem):
    row = _run(toy_problem(mode="noise")).to_dict()
    assert {"leakage", "leakage_se", "nll_b", "nll_a", "judge_learning_rate", "judge_seed"} <= row.keys()
    assert "config" not in row


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_runs(toy_problem, preset):
    r = _run(toy_problem(mode="leak", seed=9), replace(PRESETS[preset], seed=9))
    assert np.isfinite(r.leakage)
    if not PRESETS[preset].calibrate:
        assert r.temperature_a == 1.0 and r.temperature_b == 1.0


# ---------------------------------------------------------------- input validation

def test_overlapping_splits_are_rejected(toy_problem):
    p = toy_problem()
    with pytest.raises(ValueError, match="overlap"):
        _run({**p, "val_idx": p["train_idx"][:100]})


def test_class_missing_from_training_is_rejected(toy_problem):
    p = toy_problem()
    y = p["y"].copy()
    y[p["test_idx"][:5]] = 2          # class 2 exists only in the test split
    with pytest.raises(ValueError, match="never appear in the training split"):
        _run({**p, "y": y})


def test_mismatched_lengths_are_rejected(toy_problem):
    p = toy_problem()
    with pytest.raises(ValueError, match="Row counts differ"):
        _run({**p, "c_hat": p["c_hat"][:-1]})


def test_nan_inputs_are_rejected(toy_problem):
    p = toy_problem()
    c_hat = p["c_hat"].copy()
    c_hat[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _run({**p, "c_hat": c_hat})
