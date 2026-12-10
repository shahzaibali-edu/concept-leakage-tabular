"""The synthetic data of Makonnen et al. (2025), Section 2.2, with controlled leakage.

Data-generating process (noise level s, identity matrices I):
    x_i     ~ N(0, s I_d)                                 features, i = 1..n
    A       = [R_A, 0],  R_A ~ N(0, 1) of size k x b       only the first b features
                                                          drive the true concepts
    c_i     ~ Bernoulli( sigmoid(A x_i + eps_c) ),  eps_c ~ N(0, s I_k)
    B       = [0, R_B, 0],  R_B ~ N(0, 1) of size k x (d - b - l)
    l_i     = B x_i                                       the leakage signal: built
                                                          from features b+1 .. d-l,
                                                          which c never sees
    c_hat_i = sigmoid(A x_i + l_i + eps_chat),  eps_chat ~ N(0, s I_k)
    y_i     ~ Categorical( softmax( f([c_i, l_i]) + eps_y ) ),  eps_y ~ N(0, s I_J)
    f       = one-hidden-layer ReLU network, 10 hidden units, N(0, 1) weights,
              zero biases

So y depends on the true concepts AND on l_i, and c_hat secretly carries l_i:
that is leakage. A larger b leaves fewer features for l_i (d - b - l of them),
so leakage should FALL as b rises. That is the trend Figure 1 checks.

Exact replication
-----------------
generate_paper_data makes the same random draws, in the same order, from
NumPy's legacy RandomState as the authors' generate_synthetic_data_leakage
(github.com/MMakonnen/leakage-cbm, data/synthetic_data_gen.py, commit
ff47d5a). RandomState's output stream is frozen by NumPy for backwards
compatibility, so the same seed gives the same dataset. authors_validation_grid
regenerates the seeds the authors used for every configuration of their
validation experiment, so we can rebuild their exact datasets.
scripts/check_generator_matches_authors.py verifies this against a local copy
of their code.

The structure (A, B and the network f) is drawn fresh for every seed, as in
the authors' code: each simulation is a new random problem.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

__all__ = [
    "PaperDataset",
    "generate_paper_data",
    "paper_split",
    "make_paper_dataset",
    "paper_b_values",
    "authors_validation_grid",
]


@dataclass(frozen=True)
class PaperDataset:
    """One synthetic dataset plus its train/val/test split (row indices)."""

    X: np.ndarray            # (n, d) features
    c: np.ndarray            # (n, k) true binary concepts
    c_hat: np.ndarray        # (n, k) "predicted" concepts in (0, 1), with leakage
    y: np.ndarray            # (n,) labels 0..J-1
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    seed: int                # seed requested
    seed_used: int           # seed actually used (seed + retries, see make_paper_dataset)


def generate_paper_data(
    n: int, d: int, k: int, J: int, b: int, l: int, noise: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (X, c, c_hat, y) exactly as the authors' generator does.

    Args:
        n: rows. d: features. k: concepts. J: classes.
        b: number of features that drive the true concepts.
        l: number of features excluded from the leakage signal (0 in the paper).
        noise: s, the diagonal value of every noise covariance (0.5 or 2 in the paper).
        seed: seed for NumPy's legacy RandomState.

    Every draw below must stay in this order: changing it changes the dataset.
    """
    if not (0 < b <= d and k > 0 and J >= 2 and 0 <= l <= d - b):
        raise ValueError(f"Invalid configuration n={n}, d={d}, k={k}, J={J}, b={b}, l={l}.")
    rng = np.random.RandomState(seed)

    # 1. Features.
    X = rng.multivariate_normal(np.zeros(d), noise * np.eye(d), size=n)

    # 2. True concepts from the first b features.
    A = np.hstack([rng.normal(0, 1, size=(k, b)), np.zeros((k, d - b))])
    eps_c = rng.multivariate_normal(np.zeros(k), noise * np.eye(k), size=n)
    pi = 1.0 / (1.0 + np.exp(-(X @ A.T + eps_c)))
    c = rng.binomial(1, pi)

    # 3. Leakage signal from features b+1 .. d-l (unseen by the true concepts).
    size_r_b = d - b - l
    B = np.zeros((k, d))
    B[:, b:b + size_r_b] = rng.normal(0, 1, size=(k, size_r_b))
    leak = X @ B.T

    # 4. "Predicted" concepts: true-concept signal plus leakage plus noise.
    eps_chat = rng.multivariate_normal(np.zeros(k), noise * np.eye(k), size=n)
    c_hat = 1.0 / (1.0 + np.exp(-(X @ A.T + leak + eps_chat)))

    # 5. Target from a random ReLU network of [c, leak].
    hidden = 10
    W1 = rng.normal(0, 1, (2 * k, hidden))
    W2 = rng.normal(0, 1, (hidden, J))
    eps_y = rng.multivariate_normal(np.zeros(J), noise * np.eye(J), size=n)
    logits = np.maximum(0.0, np.hstack([c, leak]) @ W1) @ W2 + eps_y
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)

    # 6. One draw per row, as in the authors' code (a vectorised draw would
    #    consume the random stream differently and give different labels).
    y = np.array([rng.choice(J, p=p[i]) for i in range(n)])
    return X, c, c_hat, y


def paper_split(
    n: int, seed: int, train: float = 0.7, val: float = 0.15, test: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train/val/test row indices, split exactly as the authors do.

    Their split_data calls scikit-learn's train_test_split twice with the same
    seed: first test vs. rest, then validation vs. train within the rest.
    """
    if abs(train + val + test - 1.0) > 1e-9:
        raise ValueError("Split fractions must add up to 1.")
    idx_rest, idx_test = train_test_split(np.arange(n), test_size=test, random_state=seed)
    idx_train, idx_val = train_test_split(idx_rest, test_size=val / (train + val), random_state=seed)
    return idx_train, idx_val, idx_test


def make_paper_dataset(
    n: int, d: int, k: int, J: int, b: int, l: int, noise: float, seed: int,
    train: float = 0.7, val: float = 0.15, test: float = 0.15, max_tries: int = 10,
) -> PaperDataset:
    """Generate and split one dataset, retrying like the authors do.

    If some class is missing from the training split, the authors regenerate
    with seed + 1 (up to 10 tries). Rare at n = 10,000, common at n = 500.
    """
    s = seed
    for _ in range(max_tries):
        X, c, c_hat, y = generate_paper_data(n, d, k, J, b, l, noise, s)
        tr, va, te = paper_split(n, s, train, val, test)
        if len(np.unique(y[tr])) == J:
            return PaperDataset(X, c, c_hat, y, tr, va, te, seed=seed, seed_used=s)
        s += 1
    raise RuntimeError(f"No dataset with all {J} classes in training after {max_tries} tries (seed {seed}).")


def paper_b_values(d: int, k: int, l: int = 0, steps: int = 30) -> list[int]:
    """The b values of the authors' grid: `steps` evenly spaced integers in [k+1, d-k-l-1]."""
    lo, hi = k + 1, d - k - l - 1
    if lo > hi:
        return []
    num = min(steps, hi - lo + 1)
    return [int(v) for v in np.unique(np.linspace(lo, hi, num, dtype=int))]


# The authors' validation experiment (validate_leakage_measure.py), in their order.
AUTHORS_GRID = {
    "data_sizes": [500, 2000, 10000],
    "noise_levels": [0.5, 2.0],
    "feature_dimensions": [500, 2500],
    "number_of_concepts": [50, 200],
    "model_types": ["mlp", "random_forest", "xgboost"],
    "l_values": [0],
    "b_steps": 30,
    "num_simulations": 5,
    "base_seed": 42,
}


def authors_validation_grid() -> list[dict]:
    """Every configuration of the authors' validation run, with its 5 seeds.

    Reproduces the loop order of gen_experiment_par_grid and the seed draws
    in validate_leakage_measure.py: random.Random(42), then randint(0, 1e6)
    once per simulation, in configuration order. The authors' results CSV
    stores the mean of the 5 seeds per configuration, which lets us check
    this reconstruction (see tests/test_synthetic.py).
    """
    g = AUTHORS_GRID
    seed_rng = random.Random(g["base_seed"])
    out = []
    for n in g["data_sizes"]:
        for noise in g["noise_levels"]:
            for d in g["feature_dimensions"]:
                for k in g["number_of_concepts"]:
                    if k <= 0 or k >= d:
                        continue
                    for model_type in g["model_types"]:
                        for l in g["l_values"]:
                            for b in paper_b_values(d, k, l, g["b_steps"]):
                                seeds = [seed_rng.randint(0, 1_000_000) for _ in range(g["num_simulations"])]
                                out.append({"n": n, "noise": noise, "d": d, "k": k,
                                            "model_type": model_type, "l": l, "b": b,
                                            "J": 5, "seeds": seeds})
    return out
