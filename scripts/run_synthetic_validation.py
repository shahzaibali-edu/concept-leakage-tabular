"""Run one regime of the paper's synthetic validation (Figure 1) from a config file.

For every value of b and every simulation seed, generate the authors' dataset
(identical to theirs when [seeds] source = "authors"), then estimate leakage
with each judge preset listed in the config. Each dataset is generated once
and shared by all presets, so presets are compared on the same data.

Usage (from the repository root, with the virtual environment active):
    python scripts/run_synthetic_validation.py --config configs/synthetic/fig1_xgb_n10000_d500_k50_noise0.5.toml --jobs 8

Quick test on a few b values and one seed:
    python scripts/run_synthetic_validation.py --config <file> --jobs 8 --b-values 51 247 449 --sims 1 --out-dir results/raw/synthetic_test

Outputs, in results/synthetic_validation/<config name>/<date>_<commit>/:
    runs.csv         one row per (b, simulation, preset)
    summary.csv      per (preset, b): mean over simulations
    config.toml      copy of the config used
    provenance.json  code version, package versions, arguments, run time
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from concept_leakage import PRESETS, estimate_leakage
from concept_leakage.parallel import resolve_threads, run_parallel
from concept_leakage.provenance import get_provenance
from concept_leakage.synthetic import authors_validation_grid, make_paper_dataset, paper_b_values


def run_one(task: dict) -> list[dict]:
    """Generate one dataset and run every preset on it. Top-level for worker processes."""
    dc = task["data"]
    ds = make_paper_dataset(dc["n"], dc["d"], dc["k"], dc["J"], task["b"], dc["l"], dc["noise"],
                            task["seed"], dc["train"], dc["val"], dc["test"])
    rows = []
    for preset in task["presets"]:
        cfg = replace(PRESETS[preset], seed=task["seed"], n_threads=task["threads"])
        r = estimate_leakage(ds.c, ds.c_hat, ds.y, ds.train_idx, ds.val_idx, ds.test_idx, cfg)
        rows.append({"preset": preset, "b": task["b"], "sim": task["sim"], "seed": task["seed"],
                     "seed_used": ds.seed_used, **r.to_dict()})
    return rows


def seeds_for_b(config: dict, b: int) -> list[int]:
    sc, dc = config["seeds"], config["data"]
    if sc["source"] == "own":
        return [sc["first_seed"] + i for i in range(sc["num_simulations"])]
    if sc["source"] != "authors":
        raise ValueError("[seeds] source must be 'authors' or 'own'.")
    for g in authors_validation_grid():
        if (g["n"], g["noise"], g["d"], g["k"], g["l"], g["b"], g["model_type"]) == (
                dc["n"], dc["noise"], dc["d"], dc["k"], dc["l"], b, sc["authors_model_type"]):
            return g["seeds"][: sc["num_simulations"]]
    valid = paper_b_values(dc["d"], dc["k"], dc["l"], dc["b_steps"])
    raise ValueError(f"b={b} is not in the authors' grid for this regime. Valid values: {valid}")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    config = tomllib.loads(config_path.read_text())
    dc = config["data"]

    b_values = args.b_values or paper_b_values(dc["d"], dc["k"], dc["l"], dc["b_steps"])
    threads = resolve_threads(args.jobs, args.threads)
    tasks = []
    for b in b_values:
        seeds = seeds_for_b(config, b)
        if args.sims is not None:
            seeds = seeds[: args.sims]
        for sim, seed in enumerate(seeds):
            tasks.append({"data": dc, "b": b, "sim": sim, "seed": seed,
                          "presets": config["judges"]["presets"], "threads": threads})

    prov = get_provenance(extra={"args": vars(args), "config": config, "threads_per_run": threads})
    commit = (prov["git_commit"] or "nogit")[:7]
    out_dir = repo_root / args.out_dir / config["name"] / f"{date.today().isoformat()}_{commit}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{config['name']}: {len(b_values)} b values x {len(tasks) // len(b_values)} simulations = "
          f"{len(tasks)} datasets, presets {config['judges']['presets']}; "
          f"{args.jobs} at a time, {threads or 'all'} thread(s) each", flush=True)
    t_start = time.time()
    step = max(1, len(tasks) // 20)

    def progress(done: int, total: int) -> None:
        if done % step == 0 or done == total:
            print(f"  {done}/{total} datasets done ({time.time() - t_start:.0f}s elapsed)", flush=True)

    nested = run_parallel(run_one, tasks, jobs=args.jobs, progress=progress, threads_per_task=threads or 1)
    rows = [row for group in nested for row in group]
    prov["elapsed_seconds"] = round(time.time() - t_start, 1)

    summary = summarise(rows)
    write_csv(out_dir / "runs.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    shutil.copy(config_path, out_dir / "config.toml")
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))

    print_summary(summary)
    shown = out_dir.relative_to(repo_root) if out_dir.is_relative_to(repo_root) else out_dir
    print(f"\nFinished in {prov['elapsed_seconds']:.0f}s. Saved to {shown}")
    if prov["git_dirty"]:
        print("WARNING: uncommitted changes were present; commit before keeping these results.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="path to a TOML config in configs/synthetic/")
    parser.add_argument("--jobs", type=int, default=1, help="datasets processed at the same time")
    parser.add_argument("--threads", type=int, default=None,
                        help="XGBoost threads per run (default: 1 if --jobs > 1, else all)")
    parser.add_argument("--b-values", type=int, nargs="+", default=None, help="run only these b values")
    parser.add_argument("--sims", type=int, default=None, help="run only the first N simulations per b")
    parser.add_argument("--out-dir", default="results/synthetic_validation")
    return parser.parse_args()


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    presets = list(dict.fromkeys(r["preset"] for r in rows))
    for preset in presets:
        for b in sorted({r["b"] for r in rows}):
            g = [r for r in rows if r["preset"] == preset and r["b"] == b]
            if not g:
                continue
            leak = np.array([r["leakage"] for r in g])
            out.append({
                "preset": preset, "b": b, "n_sims": len(g),
                "leakage_mean": float(leak.mean()),
                "leakage_sd": float(leak.std(ddof=1)) if len(g) > 1 else float("nan"),
                "nll_b_mean": float(np.mean([r["nll_b"] for r in g])),
                "nll_a_mean": float(np.mean([r["nll_a"] for r in g])),
                "nll_prior_mean": float(np.mean([r["nll_prior"] for r in g])),
                "temperature_b_mean": float(np.mean([r["temperature_b"] for r in g])),
                "temperature_a_mean": float(np.mean([r["temperature_a"] for r in g])),
                "rounds_b_mean": float(np.mean([r["rounds_b"] for r in g])),
                "rounds_a_mean": float(np.mean([r["rounds_a"] for r in g])),
            })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: list[dict]) -> None:
    print(f"\n{'preset':17s} {'b':>4s} {'leakage':>8s} {'sd':>7s} {'nll_B':>7s} {'nll_A':>7s} {'T_B':>5s} {'T_A':>5s}")
    for s in summary:
        print(f"{s['preset']:17s} {s['b']:4d} {s['leakage_mean']:8.4f} {s['leakage_sd']:7.4f} "
              f"{s['nll_b_mean']:7.4f} {s['nll_a_mean']:7.4f} {s['temperature_b_mean']:5.2f} {s['temperature_a_mean']:5.2f}")


if __name__ == "__main__":
    main()
