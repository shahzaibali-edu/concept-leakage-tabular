"""Check that our generator reproduces the authors' datasets exactly.

Loads the authors' generate_synthetic_data_leakage from a local clone of their
repository (it is only run here, never copied into this repository) and
compares X, c, c_hat and y element by element for several configurations.
Also checks that our reconstruction of their seed sequence matches the mean
seeds stored in their results CSV for all configurations.

Setup (once):
    git clone https://github.com/MMakonnen/leakage-cbm data/external/leakage-cbm

Usage:
    python scripts/check_generator_matches_authors.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

from concept_leakage.synthetic import authors_validation_grid, generate_paper_data

CASES = [  # (n, d, k, J, b, l, noise, seed)
    (10000, 500, 50, 5, 51, 0, 0.5, 633561),
    (2000, 2500, 200, 5, 1000, 0, 2.0, 42),
    (500, 500, 50, 5, 400, 0, 0.5, 7),
]


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    authors_repo = Path(args.authors_repo)
    if not authors_repo.is_absolute():
        authors_repo = repo_root / authors_repo
    gen_file = authors_repo / "data" / "synthetic_data_gen.py"
    if not gen_file.exists():
        raise SystemExit(f"Not found: {gen_file}. Clone the authors' repository first (see top of this file).")

    spec = importlib.util.spec_from_file_location("authors_synthetic_data_gen", gen_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    authors_gen = module.generate_synthetic_data_leakage

    print("1. Datasets, element by element:")
    all_ok = True
    for n, d, k, J, b, l, s, seed in CASES:
        ours = generate_paper_data(n, d, k, J, b, l, s, seed)
        theirs = authors_gen(n, d, k, J, b, l, sigma_x=s * np.eye(d), sigma_c=s * np.eye(k),
                             sigma_c_hat=s * np.eye(k), sigma_y=s * np.eye(J), seed=seed)
        same = [np.array_equal(o, t) for o, t in zip(ours, theirs)]
        all_ok &= all(same)
        print(f"   n={n} d={d} k={k} b={b} noise={s} seed={seed}: "
              f"X {same[0]}, c {same[1]}, c_hat {same[2]}, y {same[3]}")

    print("2. Seed sequence vs the mean seeds in the authors' results CSV:")
    csv_path = authors_repo / "simulation_results" / "res_leak_measure_val" / "res_leak_measure_val_20250101_132955.csv"
    rows = list(csv.DictReader(csv_path.open()))
    grid = authors_validation_grid()
    bad = sum(
        not (abs(np.mean(g["seeds"]) - float(r["seed"])) < 1e-6 and int(r["b"]) == g["b"]
             and r["model_type"] == g["model_type"] and int(r["n"]) == g["n"])
        for g, r in zip(grid, rows)
    )
    all_ok &= bad == 0 and len(grid) == len(rows)
    print(f"   {len(grid)} configurations reconstructed, {len(rows)} in the CSV, mismatches: {bad}")
    print("\nALL MATCH" if all_ok else "\nMISMATCH FOUND - do not trust comparisons until this is fixed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--authors-repo", default="data/external/leakage-cbm")
    return parser.parse_args()


if __name__ == "__main__":
    main()
