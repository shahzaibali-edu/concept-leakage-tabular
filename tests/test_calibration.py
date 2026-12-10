"""Tests for temperature scaling and NLL helpers (src/concept_leakage/calibration.py)."""

import numpy as np
import pytest
from scipy.special import softmax

from concept_leakage.calibration import (
    as_two_column_logits,
    fit_temperature,
    mean_nll,
    per_sample_nll,
)


def test_binary_margins_become_two_columns_with_same_probabilities():
    margins = np.array([-2.0, 0.0, 3.0])
    z = as_two_column_logits(margins)
    assert z.shape == (3, 2)
    p1_softmax = softmax(z, axis=1)[:, 1]
    p1_sigmoid = 1.0 / (1.0 + np.exp(-margins))
    np.testing.assert_allclose(p1_softmax, p1_sigmoid, rtol=1e-12)


def test_nll_matches_hand_calculation():
    # Equal logits for 2 classes -> p = 0.5 each -> NLL = log 2.
    assert per_sample_nll(np.array([[0.0, 0.0]]), np.array([0]))[0] == pytest.approx(np.log(2))
    # Logits [log 3, 0] -> p = [0.75, 0.25].
    logits = np.array([[np.log(3.0), 0.0], [np.log(3.0), 0.0]])
    np.testing.assert_allclose(per_sample_nll(logits, np.array([0, 1])), [-np.log(0.75), -np.log(0.25)])


def test_nll_is_stable_for_huge_logits():
    logits = np.array([[1000.0, -1000.0]])
    assert np.isfinite(per_sample_nll(logits, np.array([1]))).all()


def test_fit_temperature_recovers_known_temperature():
    # Generate labels from softmax(z / 2.5); the fitted T should come back near 2.5.
    rng = np.random.default_rng(0)
    z = rng.normal(scale=3.0, size=(20_000, 3))
    p = softmax(z / 2.5, axis=1)
    y = (p.cumsum(axis=1) > rng.uniform(size=(len(z), 1))).argmax(axis=1)
    assert fit_temperature(z, y) == pytest.approx(2.5, rel=0.08)


@pytest.mark.parametrize("seed", range(5))
def test_calibration_never_worse_than_no_calibration(seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(scale=4.0, size=(500, 4))
    y = rng.integers(0, 4, size=500)              # labels unrelated to logits
    t = fit_temperature(z, y)
    assert mean_nll(z, y, t) <= mean_nll(z, y, 1.0) + 1e-12


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        per_sample_nll(np.zeros((2, 2)), np.array([0, 1]), temperature=0.0)
    with pytest.raises(ValueError):
        per_sample_nll(np.zeros((2, 2)), np.array([0, 2]))          # label out of range
    with pytest.raises(ValueError):
        fit_temperature(np.zeros((2, 2)), np.array([0, 1]), bounds=(1.5, 3.0))  # excludes T=1
    with pytest.raises(ValueError):
        as_two_column_logits(np.zeros((3, 1)))
