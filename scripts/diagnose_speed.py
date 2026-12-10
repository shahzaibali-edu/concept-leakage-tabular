"""Diagnose where a toy leakage estimate spends its time on this machine.

Times each part separately: plain Python (core speed), XGBoost per boosting
round at different thread counts, the extra cost of validation each round,
fixed per-call costs (building a DMatrix, predicting), and one full
estimate_leakage call. Compare the output between machines to find out
whether slowness comes from the CPU or from library overhead.

Usage (from the repository root, with the virtual environment active):
    python scripts/diagnose_speed.py

Takes about 1-2 minutes. Prints only; record notable results in
notes/research_log.md together with the machine description it prints.
"""

import os
import platform
import time

import numpy as np
import xgboost as xgb

from concept_leakage import JudgeConfig, estimate_leakage
from concept_leakage.toy import make_toy_problem


def timed(fn, repeats=3):
    """Best-of-N wall time in seconds (best-of reduces noise from background tasks)."""
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


print(f"cpu_count={os.cpu_count()} | {platform.platform()} | python {platform.python_version()} | xgboost {xgb.__version__}")

# 1. Single-core Python speed (no libraries involved).
def py_loop():
    s = 0
    for i in range(5_000_000):
        s += i
print(f"\n[1] pure Python loop (single core):           {timed(py_loop):.3f} s")

# Toy-sized data, exactly like one judge A in the tests: 3600 train rows, 16 features.
p = make_toy_problem(mode="leak", seed=0)
X = np.hstack([p["c_hat"], p["c"]]).astype(np.float32)
y = p["y"]
tr, va = p["train_idx"], p["val_idx"]
d_tr = xgb.DMatrix(X[tr], label=y[tr])
d_va = xgb.DMatrix(X[va], label=y[va])
base = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
        "max_depth": 3, "eta": 0.05, "subsample": 0.8, "min_child_weight": 10, "seed": 0}

# 2. Per-round cost of XGBoost on toy data, by thread count, without evaluation.
print("\n[2] XGBoost 300 rounds on toy data (3600 x 16), no evaluation:")
thread_options = [1, 2, 4, 8, os.cpu_count()]
for nt in thread_options:
    t = timed(lambda: xgb.train({**base, "nthread": nt}, d_tr, num_boost_round=300))
    print(f"    nthread={nt:>2}: {t:.3f} s  ({1000 * t / 300:.2f} ms per round)")

# 3. Same, but evaluating on the validation set every round (what early stopping needs).
print("\n[3] same, with validation evaluated every round:")
for nt in [1, 4, os.cpu_count()]:
    t = timed(lambda: xgb.train({**base, "nthread": nt}, d_tr, num_boost_round=300,
                                evals=[(d_va, "val")], verbose_eval=False))
    print(f"    nthread={nt:>2}: {t:.3f} s  ({1000 * t / 300:.2f} ms per round)")

# 4. Small fixed costs: building a DMatrix and predicting.
t_dm = timed(lambda: xgb.DMatrix(X[tr], label=y[tr]), repeats=20)
booster = xgb.train({**base, "nthread": 1}, d_tr, num_boost_round=300)
t_pred = timed(lambda: booster.predict(d_va, output_margin=True), repeats=20)
print(f"\n[4] build one DMatrix: {1000 * t_dm:.2f} ms | one prediction call: {1000 * t_pred:.2f} ms")

# 5. One full leakage estimate (two judges + calibration), by thread count.
print("\n[5] one full estimate_leakage call (toy problem, binary):")
for nt in [1, 4, None]:
    cfg = JudgeConfig(n_threads=nt)
    t = timed(lambda: estimate_leakage(p["c"], p["c_hat"], p["y"], p["train_idx"],
                                       p["val_idx"], p["test_idx"], cfg))
    r = estimate_leakage(p["c"], p["c_hat"], p["y"], p["train_idx"], p["val_idx"], p["test_idx"], cfg)
    label = "all" if nt is None else nt
    print(f"    threads={label:>3}: {t:.3f} s   (rounds used: B={r.rounds_b}, A={r.rounds_a})")

