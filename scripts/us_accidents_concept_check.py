"""E0: which concepts are common enough, and how well can each be predicted from x?

A CBM only makes sense for concepts that the inputs can actually predict. For
every candidate concept this script reports:
    - prevalence (training rows, test rows, 2016-2021 vs 2022-2023)
    - test AUC of an XGBoost classifier predicting the concept from
        all inputs / location only / weather sensors + time only
The input-group comparison shows where each concept's information comes from
(road flags: location; weather concepts: sensors).

Nothing here looks at severity, so the concept choice it supports cannot be
tuned towards a particular leakage result.

Usage (from the repository root, with the virtual environment active):
    python scripts/us_accidents_concept_check.py --jobs 8

Outputs, in results/us_accidents/concept_check/<date>_<commit>/:
    concepts.csv     one row per candidate concept
    provenance.json  code version, package versions, arguments, dataset info
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from concept_leakage.parallel import resolve_threads, run_parallel
from concept_leakage.provenance import get_provenance
from concept_leakage.us_accidents import (
    CANDIDATE_CONCEPTS,
    DEFAULT_CONCEPTS,
    LOCATION_INPUTS,
    build_dataset,
    load_cleaned,
)

INPUT_GROUPS = ("all", "location", "weather_time")
_CACHE: dict = {}


def _dataset(path: str, split: str, seed: int):
    """Build the dataset once per worker process and reuse it for every task."""
    key = (path, split, seed)
    if key not in _CACHE:
        _CACHE[key] = build_dataset(load_cleaned(path), concepts=CANDIDATE_CONCEPTS, split=split, seed=seed)
    return _CACHE[key]


def _columns(names: list[str], group: str) -> list[int]:
    if group == "all":
        return list(range(len(names)))
    if group == "location":
        return [i for i, n in enumerate(names) if n in LOCATION_INPUTS]
    return [i for i, n in enumerate(names) if n not in LOCATION_INPUTS]   # weather sensors + time


def run_one(task: dict) -> dict:
    """Fit one concept classifier on one input group. Top-level for worker processes."""
    ds = _dataset(task["data"], task["split"], task["seed"])
    j = ds.concept_names.index(task["concept"])
    cols = _columns(ds.feature_names, task["group"])
    tr = np.concatenate([ds.splits["cbm_train"], ds.splits["probe_train"]])
    va = np.concatenate([ds.splits["cbm_val"], ds.splits["probe_val"]])
    te = ds.splits["test"]
    c = ds.C[:, j].astype(np.int64)
    out = {"concept": task["concept"], "group": task["group"], "auc": float("nan"), "rounds": 0}
    if c[tr].min() == c[tr].max() or c[te].min() == c[te].max():
        return out                                   # concept constant in a split: AUC undefined
    nthread = task["threads"] if task["threads"] is not None else -1
    params = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
              "max_depth": 8, "eta": 0.1, "seed": task["seed"], "nthread": nthread}
    X = ds.X[:, cols]
    d_tr = xgb.DMatrix(X[tr], label=c[tr], nthread=nthread)
    d_va = xgb.DMatrix(X[va], label=c[va], nthread=nthread)
    booster = xgb.train(params, d_tr, num_boost_round=2000, evals=[(d_va, "val")],
                        early_stopping_rounds=50, verbose_eval=False)
    pred = booster.predict(xgb.DMatrix(X[te], nthread=nthread),
                           iteration_range=(0, booster.best_iteration + 1))
    out.update(auc=float(roc_auc_score(c[te], pred)), rounds=booster.best_iteration + 1)
    return out


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    threads = resolve_threads(args.jobs, args.threads)
    ds = _dataset(args.data, args.split, args.seed)

    tr = np.concatenate([ds.splits["cbm_train"], ds.splits["probe_train"]])
    te = ds.splits["test"]
    early, late = ds.year <= 2021, ds.year >= 2022
    tasks = [{"data": args.data, "split": args.split, "seed": args.seed, "concept": c, "group": g,
              "threads": threads} for c in CANDIDATE_CONCEPTS for g in INPUT_GROUPS]
    print(f"{len(tasks)} classifiers ({len(CANDIDATE_CONCEPTS)} concepts x {len(INPUT_GROUPS)} input groups), "
          f"{args.jobs} at a time, {threads or 'all'} thread(s) each", flush=True)
    t0 = time.time()
    results = run_parallel(run_one, tasks, jobs=args.jobs, threads_per_task=threads or 1,
                           progress=lambda d, n: print(f"  {d}/{n} done ({time.time() - t0:.0f}s)", flush=True)
                           if d % 8 == 0 or d == n else None)

    rows = []
    for j, concept in enumerate(CANDIDATE_CONCEPTS):
        c = ds.C[:, j]
        r = {g: next(x for x in results if x["concept"] == concept and x["group"] == g) for g in INPUT_GROUPS}
        rows.append({
            "concept": concept,
            "selected": concept in DEFAULT_CONCEPTS,
            "positives_train": int(c[tr].sum()),
            "prevalence_train": float(c[tr].mean()),
            "prevalence_test": float(c[te].mean()),
            "prevalence_2016_2021": float(c[early].mean()),
            "prevalence_2022_2023": float(c[late].mean()),
            "auc_all": r["all"]["auc"],
            "auc_location": r["location"]["auc"],
            "auc_weather_time": r["weather_time"]["auc"],
            "rounds_all": r["all"]["rounds"],
        })

    prov = get_provenance(extra={"args": vars(args), "threads_per_run": threads,
                                 "dataset_info": {k: v for k, v in ds.info.items() if k != "preprocessing"},
                                 "elapsed_seconds": round(time.time() - t0, 1)})
    commit = (prov["git_commit"] or "nogit")[:7]
    out_dir = repo_root / args.out_dir / f"{date.today().isoformat()}_{commit}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "concepts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))

    print(f"\nRows after dropping unknown concepts: {ds.info['rows_out']:,} "
          f"(dropped {ds.info['dropped_total']:,}). Split: {args.split}.")
    print(f"\n{'concept':16s} {'used':>4s} {'pos(train)':>10s} {'prev':>7s} {'16-21':>7s} {'22-23':>7s} "
          f"{'AUC all':>8s} {'AUC loc':>8s} {'AUC w+t':>8s}")
    for r in rows:
        print(f"{r['concept']:16s} {'yes' if r['selected'] else 'no':>4s} {r['positives_train']:10,d} "
              f"{100 * r['prevalence_train']:6.2f}% {100 * r['prevalence_2016_2021']:6.2f}% "
              f"{100 * r['prevalence_2022_2023']:6.2f}% {r['auc_all']:8.3f} {r['auc_location']:8.3f} "
              f"{r['auc_weather_time']:8.3f}")
    shown = out_dir.relative_to(repo_root) if out_dir.is_relative_to(repo_root) else out_dir
    print(f"\nFinished in {prov['elapsed_seconds']:.0f}s. Saved to {shown}")
    if prov["git_dirty"]:
        print("WARNING: uncommitted changes were present; commit before keeping these results.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/cleaned_data.parquet")
    parser.add_argument("--split", choices=["stratified", "temporal"], default="stratified")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None,
                        help="XGBoost threads per classifier (default: 1 if --jobs > 1, else all)")
    parser.add_argument("--out-dir", default="results/us_accidents/concept_check")
    return parser.parse_args()


if __name__ == "__main__":
    main()
