"""Information-theoretic leakage estimator (Makonnen et al., 2025, Eq. 3-5).

Setting
-------
A concept bottleneck model (CBM) predicts concepts c_hat from inputs x and then
the target y from c_hat only. "Leakage" is information in c_hat that helps
predict y but is not explained by the true concepts c. The paper defines it as
a conditional mutual information:

    leakage = I(y; c_hat | c) = H(y | c) - H(y | c_hat, c)

Estimation
----------
Each conditional entropy is estimated by the test-set negative log-likelihood
(NLL) of a calibrated classifier, which we call a "judge":

    judge B: g_b(c)          -> NLL_B estimates H(y | c)
    judge A: g_a(c_hat, c)   -> NLL_A estimates H(y | c_hat, c)

    leakage estimate = NLL_B - NLL_A        (in nats; 0 means no leakage)

Judge A sees everything judge B sees plus c_hat, so with perfect estimation
the difference is never negative. In practice both NLLs are estimates (a
classifier's NLL is a cross-entropy, which upper-bounds the true conditional
entropy), so small negative values can occur when there is no leakage.

Protocol used here
------------------
1. Both judges are XGBoost classifiers trained on the train split.
2. Early stopping (if enabled) and temperature scaling both use the validation
   split. The test split is used for nothing except the final NLLs.
3. Because both judges are evaluated on the same test samples, the estimate is
   a mean of paired per-sample differences d_i = nll_b_i - nll_a_i. Its standard
   error is std(d) / sqrt(n_test). This captures noise from the finite test set
   only; variation from training randomness is captured by repeating runs with
   different seeds.

Differences from the authors' code (github.com/MMakonnen/leakage-cbm) are
deliberate and are listed in notes/research_log.md. Presets that mimic the
authors' settings are provided in PRESETS so the differences can be measured.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import xgboost as xgb
from numpy.typing import ArrayLike

from .calibration import (
    as_two_column_logits,
    authors_log_probs,
    fit_temperature,
    fit_temperature_authors_lbfgs,
    per_sample_nll,
)

__all__ = ["JudgeConfig", "PRESETS", "LeakageResult", "estimate_leakage"]


@dataclass(frozen=True)
class JudgeConfig:
    """Settings for the two XGBoost judges.

    The defaults are deliberately shallow and regularised. On toy problems
    with known answers (see notes/research_log.md, 2026-12-09), deeper trees
    overfit the extra c_hat columns, which pushes judge A's NLL up and makes
    leakage estimates biased downwards (negative when the truth is zero, and
    small real leakage can be hidden). Shallow trees reduced that bias and
    detected real leakage more strongly.

    Attributes:
        learning_rate: XGBoost eta (step size per boosting round).
        max_rounds: maximum number of boosting rounds.
        early_stopping_rounds: stop when validation NLL has not improved for
            this many rounds; None trains for exactly max_rounds.
        max_depth: maximum tree depth.
        min_child_weight: minimum sum of instance weight needed in a leaf.
        subsample: fraction of rows sampled per tree (1.0 = all rows).
        colsample_bytree: fraction of columns sampled per tree.
        reg_lambda: L2 regularisation on leaf weights.
        calibrate: fit a temperature on the validation split before computing
            test NLLs.
        calibration: how the temperature is fitted. "exact" finds the
            optimum (ours). "authors_lbfgs" reproduces the authors' routine
            (L-BFGS, lr 0.01, 50 iterations, on log clipped probabilities),
            used only to reproduce their numbers.
        n_threads: number of CPU threads; None lets XGBoost decide.
        seed: random seed passed to XGBoost.
    """

    learning_rate: float = 0.05
    max_rounds: int = 2000
    early_stopping_rounds: int | None = 50
    max_depth: int = 3
    min_child_weight: float = 10.0
    subsample: float = 0.8
    colsample_bytree: float = 1.0
    reg_lambda: float = 1.0
    calibrate: bool = True
    calibration: str = "exact"
    n_threads: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.calibration not in ("exact", "authors_lbfgs"):
            raise ValueError(f"calibration must be 'exact' or 'authors_lbfgs', got {self.calibration!r}.")


_XGB_LIBRARY_DEFAULTS = dict(
    max_depth=6, min_child_weight=1.0, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0
)

PRESETS: dict[str, JudgeConfig] = {
    # Our default: shallow regularised trees, early stopping on validation
    # NLL, then temperature scaling.
    "default": JudgeConfig(),
    # Approximates the authors' synthetic validation (Figure 1): XGBoost
    # library defaults (eta 0.3, 100 rounds, depth 6) + temperature scaling.
    "paper_validation": JudgeConfig(
        learning_rate=0.3, max_rounds=100, early_stopping_rounds=None, calibrate=True,
        **_XGB_LIBRARY_DEFAULTS,
    ),
    # Reproduces the authors' validation pipeline as closely as we can:
    # XGBoost library defaults + their temperature-fitting routine.
    "paper_replica": JudgeConfig(
        learning_rate=0.3, max_rounds=100, early_stopping_rounds=None, calibrate=True,
        calibration="authors_lbfgs", **_XGB_LIBRARY_DEFAULTS,
    ),
    # Approximates the authors' CBM experiment (Figure 2): eta 0.001 for 100
    # rounds and no temperature scaling. Used to test the hypothesis that these
    # settings shrink the leakage estimate.
    "paper_cbm": JudgeConfig(
        learning_rate=0.001, max_rounds=100, early_stopping_rounds=None, calibrate=False,
        **_XGB_LIBRARY_DEFAULTS,
    ),
    # For real tabular data (US Accidents). On the raw inputs x, depth-3 judges
    # were still improving at the 2000-round cap, so I(x; y | c) was
    # underestimated. Depth 6 with eta 0.1 converges in a few hundred rounds;
    # depth 8 gave the same estimates (notes/research_log.md, 2026-12-10, CBM).
    "tabular": JudgeConfig(learning_rate=0.1, max_rounds=5000, max_depth=6),
}


@dataclass(frozen=True)
class LeakageResult:
    """Output of estimate_leakage. All NLL values are in nats per sample.

    Attributes:
        leakage: NLL_B - NLL_A, the leakage estimate.
        leakage_se: standard error of the leakage (test-sample noise only).
        ci95_low, ci95_high: 95% normal-approximation interval for the leakage.
        nll_prior: NLL of predicting the training class frequencies for every
            test sample. Approximates H(y); both judges should beat it.
        nll_b: test NLL of judge B (estimates H(y | c)).
        nll_a: test NLL of judge A (estimates H(y | c_hat, c)).
        temperature_b, temperature_a: fitted temperatures (1.0 if not calibrated).
        rounds_b, rounds_a: boosting rounds actually used by each judge.
        n_train, n_val, n_test: split sizes.
        n_classes: number of target classes.
        n_concepts: number of true-concept columns (c).
        n_chat_features: number of predicted-concept columns (c_hat).
        config: the JudgeConfig used.
    """

    leakage: float
    leakage_se: float
    ci95_low: float
    ci95_high: float
    nll_prior: float
    nll_b: float
    nll_a: float
    temperature_b: float
    temperature_a: float
    rounds_b: int
    rounds_a: int
    n_train: int
    n_val: int
    n_test: int
    n_classes: int
    n_concepts: int
    n_chat_features: int
    config: JudgeConfig = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Flat dictionary (config fields prefixed with 'judge_'), ready for a CSV row."""
        out = {k: v for k, v in asdict(self).items() if k != "config"}
        out.update({f"judge_{k}": v for k, v in asdict(self.config).items()})
        return out


def estimate_leakage(
    c: ArrayLike,
    c_hat: ArrayLike,
    y: ArrayLike,
    train_idx: ArrayLike,
    val_idx: ArrayLike,
    test_idx: ArrayLike,
    config: JudgeConfig | None = None,
) -> LeakageResult:
    """Estimate leakage I(y; c_hat | c) with two calibrated XGBoost judges.

    Args:
        c: true concepts, shape (n, k). Binary (0/1 or bool) or numeric.
        c_hat: predicted concepts (usually probabilities), shape (n, k').
            k' may differ from k, e.g. for concept embeddings.
        y: integer class labels 0..J-1, shape (n,).
        train_idx, val_idx, test_idx: the three splits, each given either as
            integer row indices or as a boolean mask of length n. They must
            not overlap.
        config: judge settings; defaults to JudgeConfig().

    Returns:
        A LeakageResult.

    Raises:
        ValueError: on inconsistent shapes, overlapping or empty splits, labels
            that are not 0..J-1, or a class missing from the training split.
    """
    cfg = config if config is not None else JudgeConfig()
    c_arr, c_hat_arr, y_arr = _validate_arrays(c, c_hat, y)
    n = len(y_arr)
    tr, va, te = (_as_indices(s, n, name) for s, name in
                  [(train_idx, "train_idx"), (val_idx, "val_idx"), (test_idx, "test_idx")])
    _check_disjoint(tr, va, te)
    n_classes = _check_labels(y_arr, tr)

    # Baseline: predict the training class frequencies for everyone (~ H(y)).
    freq = np.bincount(y_arr[tr], minlength=n_classes) / len(tr)
    nll_prior = float(-np.log(freq[y_arr[te]]).mean())

    # Judge B sees only the true concepts. Judge A also sees the predicted ones.
    x_b = c_arr
    x_a = np.hstack([c_hat_arr, c_arr])

    nll_b_i, t_b, r_b = _fit_and_score(x_b, y_arr, tr, va, te, n_classes, cfg)
    nll_a_i, t_a, r_a = _fit_and_score(x_a, y_arr, tr, va, te, n_classes, cfg)

    d = nll_b_i - nll_a_i                      # paired per-sample differences
    leakage = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")

    return LeakageResult(
        leakage=leakage,
        leakage_se=se,
        ci95_low=leakage - 1.96 * se,
        ci95_high=leakage + 1.96 * se,
        nll_prior=nll_prior,
        nll_b=float(nll_b_i.mean()),
        nll_a=float(nll_a_i.mean()),
        temperature_b=t_b,
        temperature_a=t_a,
        rounds_b=r_b,
        rounds_a=r_a,
        n_train=len(tr),
        n_val=len(va),
        n_test=len(te),
        n_classes=n_classes,
        n_concepts=c_arr.shape[1],
        n_chat_features=c_hat_arr.shape[1],
        config=cfg,
    )


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

def _fit_and_score(
    x: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    n_classes: int,
    cfg: JudgeConfig,
) -> tuple[np.ndarray, float, int]:
    """Train one judge, calibrate it on validation, return per-sample test NLL."""
    booster, n_rounds = _fit_xgb(x[tr], y[tr], x[va], y[va], n_classes, cfg)
    logits_val = _predict_logits(booster, x[va], n_rounds, cfg)
    logits_test = _predict_logits(booster, x[te], n_rounds, cfg)
    if not cfg.calibrate:
        temperature = 1.0
    elif cfg.calibration == "authors_lbfgs":
        logits_val, logits_test = authors_log_probs(logits_val), authors_log_probs(logits_test)
        temperature = fit_temperature_authors_lbfgs(logits_val, y[va])
    else:
        temperature = fit_temperature(logits_val, y[va])
    return per_sample_nll(logits_test, y[te], temperature), temperature, n_rounds


def _fit_xgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    cfg: JudgeConfig,
) -> tuple[xgb.Booster, int]:
    """Train an XGBoost classifier; return the booster and the rounds to use."""
    params: dict[str, Any] = {
        "eta": cfg.learning_rate,
        "max_depth": cfg.max_depth,
        "min_child_weight": cfg.min_child_weight,
        "subsample": cfg.subsample,
        "colsample_bytree": cfg.colsample_bytree,
        "lambda": cfg.reg_lambda,
        "tree_method": "hist",
        "seed": cfg.seed,
    }
    if n_classes == 2:
        params.update(objective="binary:logistic", eval_metric="logloss")
    else:
        params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    if cfg.n_threads is not None:
        params["nthread"] = cfg.n_threads

    # The thread limit must also be passed when building each DMatrix:
    # otherwise XGBoost uses every core just to load the data, which defeats
    # running several experiments side by side (research log, 2026-12-10).
    d_tr = xgb.DMatrix(x_tr, label=y_tr, nthread=_dmatrix_threads(cfg))
    d_va = xgb.DMatrix(x_va, label=y_va, nthread=_dmatrix_threads(cfg))
    booster = xgb.train(
        params,
        d_tr,
        num_boost_round=cfg.max_rounds,
        evals=[(d_va, "val")],
        early_stopping_rounds=cfg.early_stopping_rounds,
        verbose_eval=False,
    )
    if cfg.early_stopping_rounds is not None:
        n_rounds = booster.best_iteration + 1
    else:
        n_rounds = cfg.max_rounds
    return booster, n_rounds


def _predict_logits(booster: xgb.Booster, x: np.ndarray, n_rounds: int, cfg: JudgeConfig) -> np.ndarray:
    """Raw scores before the sigmoid/softmax, as (n, J) logits."""
    d = xgb.DMatrix(x, nthread=_dmatrix_threads(cfg))
    margins = booster.predict(d, output_margin=True, iteration_range=(0, n_rounds))
    return as_two_column_logits(margins)


def _dmatrix_threads(cfg: JudgeConfig) -> int:
    """Threads for building a DMatrix: the configured number, or -1 (all cores)."""
    return cfg.n_threads if cfg.n_threads is not None else -1


def _validate_arrays(c: ArrayLike, c_hat: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_arr = np.asarray(c, dtype=np.float32)
    c_hat_arr = np.asarray(c_hat, dtype=np.float32)
    y_raw = np.asarray(y)
    if c_arr.ndim == 1:
        c_arr = c_arr[:, None]
    if c_hat_arr.ndim == 1:
        c_hat_arr = c_hat_arr[:, None]
    if y_raw.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y_raw.shape}.")
    n = len(y_raw)
    if c_arr.shape[0] != n or c_hat_arr.shape[0] != n:
        raise ValueError(
            f"Row counts differ: c {c_arr.shape[0]}, c_hat {c_hat_arr.shape[0]}, y {n}."
        )
    if not (np.isfinite(c_arr).all() and np.isfinite(c_hat_arr).all()):
        raise ValueError("c and c_hat must not contain NaN or infinite values.")
    if not np.array_equal(y_raw, np.round(y_raw)):
        raise ValueError("y must contain integer class labels.")
    return c_arr, c_hat_arr, y_raw.astype(np.int64)


def _as_indices(split: ArrayLike, n: int, name: str) -> np.ndarray:
    s = np.asarray(split)
    if s.dtype == bool:
        if s.shape != (n,):
            raise ValueError(f"{name}: boolean mask must have length {n}, got {s.shape}.")
        s = np.flatnonzero(s)
    s = s.astype(np.int64)
    if s.ndim != 1 or len(s) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D index array or mask.")
    if s.min() < 0 or s.max() >= n:
        raise ValueError(f"{name} contains indices outside [0, {n - 1}].")
    if len(np.unique(s)) != len(s):
        raise ValueError(f"{name} contains duplicate indices.")
    return s


def _check_disjoint(tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> None:
    for (a, b, label) in [(tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")]:
        if np.intersect1d(a, b).size > 0:
            raise ValueError(f"Splits overlap ({label}). Each row must be in one split only.")


def _check_labels(y: np.ndarray, tr: np.ndarray) -> int:
    if y.min() < 0:
        raise ValueError("Labels must be non-negative integers 0..J-1.")
    n_classes = int(y.max()) + 1
    if n_classes < 2:
        raise ValueError("Need at least two classes.")
    present = np.unique(y[tr])
    if len(present) != n_classes:
        missing = sorted(set(range(n_classes)) - set(present.tolist()))
        raise ValueError(
            f"Classes {missing} never appear in the training split. Re-encode labels "
            "to 0..J-1 using only classes present in training, or use a stratified split."
        )
    return n_classes
