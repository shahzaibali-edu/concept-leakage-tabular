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
    "authors_log_probs",
    "fit_temperature_authors_lbfgs",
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


# --------------------------------------------------------------------------
# Replica of the authors' temperature scaling (for comparison only)
# --------------------------------------------------------------------------

def authors_log_probs(logits: ArrayLike) -> np.ndarray:
    """log(clip(softmax(logits), 1e-9, 1 - 1e-9)), as the authors' XGBoost wrapper computes.

    They calibrate XGBoost on the log of clipped predicted probabilities. For
    any probability not hitting the clip, this differs from the raw logits by
    a per-row constant, which a softmax ignores.
    """
    z = as_two_column_logits(logits)
    p = np.exp(log_softmax(z, axis=1))
    return np.log(np.clip(p, 1e-9, 1.0 - 1e-9))


def fit_temperature_authors_lbfgs(
    logits: ArrayLike,
    y: ArrayLike,
    lr: float = 0.01,
    max_iter: int = 50,
    tolerance_grad: float = 1e-7,
    tolerance_change: float = 1e-9,
) -> float:
    """Fit T the way the authors' code does: torch.optim.LBFGS(lr=0.01, max_iter=50).

    Re-implements PyTorch's L-BFGS (no line search) for a single parameter T,
    starting from T = 1, minimising mean cross-entropy of softmax(logits / T).
    It follows torch.optim.LBFGS step by step: the first step is
    lr * min(1, 1/|g|) * (-g), every later step is lr times the quasi-Newton
    direction, with PyTorch's default stopping rules.

    With lr = 0.01 each step covers only about 1% of the quasi-Newton step,
    so 50 iterations may stop well short of the best temperature. Pass the
    output of authors_log_probs as `logits` to match their pipeline.

    Use this only to reproduce the authors' numbers. For our own estimates,
    fit_temperature finds the optimum.
    """
    z = as_two_column_logits(logits)
    y = np.asarray(y, dtype=np.int64)
    rows = np.arange(len(y))

    def loss_and_grad(t: float) -> tuple[float, float]:
        scaled = z / t
        log_p = log_softmax(scaled, axis=1)
        loss = float(-log_p[rows, y].mean())
        p = np.exp(log_p)
        # dL/dT = mean_i( z_iy - sum_j p_ij z_ij ) / T^2
        grad = float(((z[rows, y] - (p * z).sum(axis=1)) / t**2).mean())
        return loss, grad

    t_param = 1.0
    max_eval = max_iter * 5 // 4
    loss, g = loss_and_grad(t_param)
    if abs(g) <= tolerance_grad:
        return t_param

    old_dirs: list[float] = []   # y_k = g_{k+1} - g_k
    old_stps: list[float] = []   # s_k = step taken
    h_diag = 1.0
    d = step = prev_g = prev_loss = 0.0
    evals = 1
    for n_iter in range(1, max_iter + 1):
        if n_iter == 1:
            d = -g
        else:
            y_k = g - prev_g
            s_k = d * step
            ys = y_k * s_k
            if ys > 1e-10:
                old_dirs.append(y_k)
                old_stps.append(s_k)
                h_diag = ys / (y_k * y_k)
            # Two-loop recursion (one dimension, but kept general).
            q = -g
            al = []
            for y_i, s_i in zip(reversed(old_dirs), reversed(old_stps)):
                a = (s_i * q) / (y_i * s_i)
                al.append(a)
                q -= a * y_i
            r = q * h_diag
            for (y_i, s_i), a in zip(zip(old_dirs, old_stps), reversed(al)):
                be = (y_i * r) / (y_i * s_i)
                r += s_i * (a - be)
            d = r
        prev_g, prev_loss = g, loss
        step = min(1.0, 1.0 / abs(g)) * lr if n_iter == 1 else lr
        if g * d > -tolerance_change:
            break
        t_param += step * d
        if n_iter != max_iter:
            loss, g = loss_and_grad(t_param)
            evals += 1
        if n_iter == max_iter or evals >= max_eval:
            break
        if abs(g) <= tolerance_grad or abs(d * step) <= tolerance_change:
            break
        if abs(loss - prev_loss) < tolerance_change:
            break
    return float(t_param)
