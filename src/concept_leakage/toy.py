"""Toy problems where the true amount of leakage is known.

Used by the unit tests and by scripts/check_estimator.py to check that the
estimator gives the right answer before it is used on real data.

Data-generating process
-----------------------
    c      k independent binary concepts, each 0/1 with probability 0.5
    h      a hidden variable ~ N(0, 1) that the concepts do not capture
    y      class label drawn from softmax( (2c - 1) W  +  beta * h * v )
           so y depends on the concepts AND (if beta > 0) on h

How c_hat (the "predicted concepts") is built decides the true leakage:
    "copy"     c_hat = c                         -> no extra information: leakage = 0
    "noise"    c_hat ~ Uniform(0, 1), unrelated   -> no extra information: leakage = 0
    "noisy_c"  c_hat = sigmoid(3(2c-1) + noise)  -> tracks c, nothing more: leakage = 0
    "leak"     c_hat = sigmoid(3(2c-1) + alpha*h + noise)
               -> c_hat secretly carries h, and h helps predict y: leakage > 0,
                  larger for larger alpha

The weights W and v are fixed (seeded separately), so changing `seed` only
changes the random sample, never the problem itself.

This is NOT the synthetic generator from the paper (Section 2.2); that one
lives in its own module.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MODES", "make_toy_problem"]

MODES = ("copy", "noise", "noisy_c", "leak")


def make_toy_problem(
    n: int = 6000,
    k: int = 8,
    n_classes: int = 2,
    beta: float = 1.5,
    alpha: float = 1.0,
    mode: str = "leak",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build one toy dataset with a 60/20/20 train/val/test split.

    Args:
        n: number of rows.
        k: number of binary concepts.
        n_classes: number of target classes (>= 2).
        beta: how strongly the hidden variable h affects y.
        alpha: how strongly c_hat carries h (only used when mode="leak").
        mode: one of "copy", "noise", "noisy_c", "leak" (see module docstring).
        seed: random seed for the sample (the problem structure is fixed).

    Returns:
        Dict with keys c, c_hat, y, train_idx, val_idx, test_idx.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}.")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2.")

    structure = np.random.default_rng(12345)           # fixed problem structure
    W = structure.normal(size=(k, n_classes))
    v = np.linspace(-1.0, 1.0, n_classes)

    rng = np.random.default_rng(seed)                   # sampling randomness
    c = rng.binomial(1, 0.5, size=(n, k))
    h = rng.normal(size=n)
    scores = (2 * c - 1) @ W + beta * h[:, None] * v[None, :]
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    y = (p.cumsum(axis=1) > rng.uniform(size=(n, 1))).argmax(axis=1)

    if mode == "copy":
        c_hat = c.astype(float)
    elif mode == "noise":
        c_hat = rng.uniform(size=(n, k))
    elif mode == "noisy_c":
        c_hat = _sigmoid(3 * (2 * c - 1) + rng.normal(size=(n, k)))
    else:
        c_hat = _sigmoid(3 * (2 * c - 1) + alpha * h[:, None] + rng.normal(size=(n, k)))

    perm = rng.permutation(n)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    return {
        "c": c,
        "c_hat": c_hat,
        "y": y,
        "train_idx": perm[:n_tr],
        "val_idx": perm[n_tr:n_tr + n_va],
        "test_idx": perm[n_tr + n_va:],
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))
