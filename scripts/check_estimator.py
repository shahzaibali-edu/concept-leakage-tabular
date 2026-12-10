"""Check the leakage estimator on toy problems with known answers.

For every judge preset and every toy scenario, run the estimator over several
random seeds and record the leakage estimates. This is how the default judge
settings were chosen (see notes/research_log.md, 2026-12-09), and it should be
re-run whenever estimator.py changes.

Expected behaviour of a good estimator:
    copy, noise, noisy_c    -> leakage close to 0 (true leakage is 0)
    leak, alpha = 0.3/1/1.5 -> clearly positive, increasing with alpha

Usage (from the repository root, with the virtual environment active):
    python scripts/check_estimator.py                       # 20 seeds, one process
    python scripts/check_estimator.py --seeds 50 --jobs 8   # 8 runs at a time

With --jobs > 1, each run uses 1 thread unless --threads is given. Results
depend very slightly on the thread count (floating-point summation order),
so compare runs made with the same --threads setting.

Outputs, in results/estimator_checks/<date>_<commit>/:
    runs.csv         one row per (preset, scenario, seed)
    summary.csv      mean / sd / min / max per (preset, scenario)
    provenance.json  code version, package versions, arguments
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from concept_leakage import PRESETS, estimate_leakage
from concept_leakage.parallel import resolve_threads, run_parallel
from concept_leakage.provenance import get_provenance
from concept_leakage.toy import make_toy_problem

# (name, true leakage is zero?, toy-problem arguments)
SCENARIOS = [
    ("copy_J2", True, dict(mode="copy")),
    ("noise_J2", True, dict(mode="noise")),
    ("noisy_c_J2", True, dict(mode="noisy_c")),
    ("leak_a0.3_J2", False, dict(mode="leak", alpha=0.3)),
    ("leak_a1.0_J2", False, dict(mode="leak", alpha=1.0)),
    ("leak_a1.5_J2", False, dict(mode="leak", alpha=1.5)),
    ("noisy_c_J3", True, dict(mode="noisy_c", n_classes=3)),
    ("leak_a1.5_J3", False, dict(mode="leak", alpha=1.5, n_classes=3)),
]


def run_one(task: dict) -> dict:
    """One estimator run. Top-level so worker processes can import it."""
    p = make_toy_problem(n=task["n"], seed=task["seed"], **task["toy_kwargs"])
    cfg = replace(PRESETS[task["preset"]], seed=task["seed"], n_threads=task["threads"])
    r = estimate_leakage(p["c"], p["c_hat"], p["y"], p["train_idx"], p["val_idx"], p["test_idx"], cfg)
    return {"preset": task["preset"], "scenario": task["scenario"],
            "true_leakage_is_zero": task["true_zero"], "data_seed": task["seed"], **r.to_dict()}


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    threads = resolve_threads(args.jobs, args.threads)
    prov = get_provenance(extra={"args": vars(args), "threads_per_run": threads})
    commit = (prov["git_commit"] or "nogit")[:7]
    out_dir = repo_root / args.out_dir / f"{date.today().isoformat()}_{commit}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        {"preset": preset, "scenario": name, "true_zero": true_zero, "toy_kwargs": kwargs,
         "seed": seed, "n": args.n, "threads": threads}
        for preset in args.presets
        for name, true_zero, kwargs in SCENARIOS
        for seed in range(args.seeds)
    ]
    print(f"{len(tasks)} runs, {args.jobs} at a time, {threads or 'all'} thread(s) each", flush=True)

    t_start = time.time()
    step = max(1, len(tasks) // 10)

    def progress(done: int, total: int) -> None:
        if done % step == 0 or done == total:
            print(f"  {done}/{total} runs done ({time.time() - t_start:.0f}s elapsed)", flush=True)

    rows = run_parallel(run_one, tasks, jobs=args.jobs, progress=progress,
                        threads_per_task=threads or 1)
    elapsed = time.time() - t_start
    prov["elapsed_seconds"] = round(elapsed, 1)

    summary = summarise(rows)
    write_csv(out_dir / "runs.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))

    print_summary(summary)
    shown = out_dir.relative_to(repo_root) if out_dir.is_relative_to(repo_root) else out_dir
    print(f"\nFinished in {elapsed:.0f}s. Saved to {shown}")
    if prov["git_dirty"]:
        print("WARNING: uncommitted changes were present; commit before keeping these results.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=20, help="random seeds per scenario")
    parser.add_argument("--n", type=int, default=6000, help="rows per toy dataset")
    parser.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    parser.add_argument("--jobs", type=int, default=1, help="runs executed at the same time (processes)")
    parser.add_argument("--threads", type=int, default=None,
                        help="XGBoost threads per run (default: 1 if --jobs > 1, else all)")
    parser.add_argument("--out-dir", default="results/estimator_checks")
    return parser.parse_args()


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["preset"], r["scenario"]) for r in rows}, key=lambda k: (k[0], k[1]))
    for preset, scenario in keys:
        group = [r for r in rows if r["preset"] == preset and r["scenario"] == scenario]
        vals = np.array([r["leakage"] for r in group])
        out.append({
            "preset": preset,
            "scenario": scenario,
            "true_leakage_is_zero": group[0]["true_leakage_is_zero"],
            "n_runs": len(vals),
            "mean": round(float(vals.mean()), 4),
            "sd": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else float("nan"),
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
            "share_ci_above_zero": round(float(np.mean([r["ci95_low"] > 0 for r in group])), 2),
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: list[dict]) -> None:
    print(f"\n{'preset':17s} {'scenario':14s} {'truth':6s} {'mean':>8s} {'sd':>7s} {'min':>8s} {'max':>8s} {'CI>0':>5s}")
    for s in summary:
        truth = "0" if s["true_leakage_is_zero"] else ">0"
        print(f"{s['preset']:17s} {s['scenario']:14s} {truth:6s} {s['mean']:+8.4f} {s['sd']:7.4f} "
              f"{s['min']:+8.4f} {s['max']:+8.4f} {s['share_ci_above_zero']:5.2f}")


if __name__ == "__main__":
    main()
