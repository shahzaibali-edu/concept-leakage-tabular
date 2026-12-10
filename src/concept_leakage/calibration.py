"""Temperature scaling and negative log-likelihood (NLL) helpers.

Temperature scaling (Guo et al., 2017) divides a classifier's logits by one
number T > 0 before the softmax:

    p = softmax(z / T)

T > 1 makes the probabilities less confident, T < 1 makes them more confident.
The predicted class never changes, only how sure the model claims to be.
T is chosen to minimise the NLL on a validation split.

Why it matters here: the leakage measure compares the NLL of two classifiers.
NLL punishes over-confidence heavily, so an uncalibrated classifier can look
worse (or better) for reasons that have nothing to do with the information it
has. Makonnen et al. (2025) calibrate both classifiers for this reason.

Implementation note: the paper fits T with L-BFGS in PyTorch. We fit it with a
bounded one-dimensional search over log(T) using SciPy. The objective (mean
validation NLL) is the same; only the optimiser differs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

__all__ = [
    "as_two_column_logits",
    "per_sample_nll",
    "mean_nll",
    "fit_temperature",
]


def as_two_column_logits(logits: ArrayLike) -> np.ndarray:
    """Return logits with one column per class.

    Binary classifiers often output a single margin m per sample, where
    P(y = 1) = sigmoid(m). The two-column version [0, m] gives exactly the same
    probabilities under a softmax, so every function below can treat binary and
    multiclass problems the same way.

    Args:
        logits: array of shape (n,) for binary margins, or (n, J) for J classes.

    Returns:
        Array of shape (n, J) with J >= 2.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 1:
        return np.column_stack([np.zeros_like(z), z])
    if z.ndim == 2 and z.shape[1] >= 2:
        return z
    raise ValueError(f"Expected logits of shape (n,) or (n, J>=2), got {z.shape}.")


def per_sample_nll(logits: ArrayLike, y: ArrayLike, temperature: float = 1.0) -> np.ndarray:
    """NLL of the true label for each sample, in nats: -log p(y_i | x_i).

    Uses log_softmax, which is numerically stable (no overflow for large
    logits, no log(0)).

    Args:
        logits: (n,) binary margins or (n, J) class logits.
        y: integer labels in {0, ..., J-1}, shape (n,).
        temperature: T > 0; logits are divided by T before the softmax.

    Returns:
        Array of shape (n,) with one NLL value per sample.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    z = as_two_column_logits(logits)
    y = np.asarray(y, dtype=np.int64)
    if y.shape != (z.shape[0],):
        raise ValueError(f"y has shape {y.shape}, expected ({z.shape[0]},).")
    if y.min() < 0 or y.max() >= z.shape[1]:
        raise ValueError("Labels must lie in {0, ..., J-1}.")
    log_p = log_softmax(z / temperature, axis=1)
    return -log_p[np.arange(len(y)), y]


def mean_nll(logits: ArrayLike, y: ArrayLike, temperature: float = 1.0) -> float:
    """Average NLL over samples, in nats."""
    return float(per_sample_nll(logits, y, temperature).mean())


def fit_temperature(
    logits: ArrayLike,
    y: ArrayLike,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Find the temperature T that minimises mean NLL on (logits, y).

    Call this on the validation split only, never on the test split.

    The search runs over log(T) because temperature is a scale parameter:
    going from T=0.5 to T=1 matters as much as going from T=1 to T=2.
    T = 1 (no change) is always inside the default bounds, so calibration can
    never make the validation NLL worse than leaving the logits unchanged.

    Args:
        logits: validation logits, (n,) or (n, J).
        y: validation labels, shape (n,).
        bounds: smallest and largest temperature allowed.

    Returns:
        The fitted temperature T.
    """
    lo, hi = bounds
    if not 0 < lo < 1 < hi:
        raise ValueError("bounds must satisfy 0 < low < 1 < high so that T=1 is allowed.")
    z = as_two_column_logits(logits)
    y = np.asarray(y, dtype=np.int64)

    def objective(log_t: float) -> float:
        return mean_nll(z, y, float(np.exp(log_t)))

    result = minimize_scalar(
        objective,
        bounds=(np.log(lo), np.log(hi)),
        method="bounded",
        options={"xatol": 1e-4},
    )
    t_best = float(np.exp(result.x))
    # Guard: the bounded search is very reliable, but if it ever returns a
    # point worse than T=1, keep T=1 (no calibration is better than bad calibration).
    if objective(result.x) > objective(0.0):
        t_best = 1.0
    return t_best
