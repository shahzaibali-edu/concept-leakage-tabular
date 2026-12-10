"""Compare a synthetic-validation run with the authors' published results.

Reads our summary.csv and the authors' results CSV, keeps the authors' rows
for the same regime (n, d, k, noise, l, model type), matches them on b, and
reports for every preset:
    - mean and largest absolute difference from the authors' leakage
    - correlation with the authors' leakage across b
    - the trend: Spearman correlation of leakage with b (negative = leakage
      falls as b rises, which is what the paper expects)
It also saves comparison.csv and comparison.png into the run folder.

The authors' CSV is not part of this repository (their code has no licence).
Get it by cloning their repository into data/external/ (ignored by git):
    git clone https://github.com/MMakonnen/leakage-cbm data/external/leakage-cbm

Usage:
    python scripts/compare_with_authors.py --run results/synthetic_validation/<name>/<date>_<commit>
"""

from __future__ import annotations

import argparse
import csv
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without opening a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

DEFAULT_AUTHORS_CSV = (
    "data/external/leakage-cbm/simulation_results/res_leak_measure_val/"
    "res_leak_measure_val_20250101_132955.csv"
)
PRESET_STYLE = {
    "paper_replica": ("#378ADD", "o", "Ours: authors' settings + their calibration (replica)"),
    "paper_validation": ("#1D9E75", "s", "Ours: authors' settings + converged calibration"),
    "default": ("#D85A30", "^", "Ours: regularised judges (default)"),
}


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    run_dir = Path(args.run)
    config = tomllib.loads((run_dir / "config.toml").read_text())
    dc, sc = config["data"], config["seeds"]

    ours = list(csv.DictReader((run_dir / "summary.csv").open()))
    authors_path = Path(args.authors_csv)
    if not authors_path.is_absolute():
        authors_path = repo_root / authors_path
    if not authors_path.exists():
        raise SystemExit(f"Authors' CSV not found at {authors_path}. See the instructions at the top of this script.")
    authors = [
        r for r in csv.DictReader(authors_path.open())
        if int(r["n"]) == dc["n"] and int(r["d"]) == dc["d"] and int(r["k"]) == dc["k"]
        and float(r["noise_level"]) == dc["noise"] and int(r["l"]) == dc["l"]
        and r["model_type"] == sc.get("authors_model_type", "xgboost")
    ]
    a_by_b = {int(r["b"]): r for r in authors}
    presets = list(dict.fromkeys(r["preset"] for r in ours))
    b_values = sorted({int(r["b"]) for r in ours} & set(a_by_b))
    if not b_values:
        raise SystemExit("No b values in common with the authors' results for this regime.")

    table = []
    for b in b_values:
        row = {"b": b,
               "authors_leakage": float(a_by_b[b]["leakage_estimate"]),
               "authors_nll_b": float(a_by_b[b]["avg_nll_gb"]),
               "authors_nll_a": float(a_by_b[b]["avg_nll_ga"])}
        for p in presets:
            o = next(r for r in ours if r["preset"] == p and int(r["b"]) == b)
            row[f"{p}_leakage"] = float(o["leakage_mean"])
            row[f"{p}_nll_b"] = float(o["nll_b_mean"])
            row[f"{p}_nll_a"] = float(o["nll_a_mean"])
        table.append(row)

    write_csv(run_dir / "comparison.csv", table)
    report(table, presets, ours)
    plot(table, presets, config["name"], run_dir / "comparison.png")
    resolved = run_dir.resolve()
    shown = resolved.relative_to(repo_root) if resolved.is_relative_to(repo_root) else resolved
    print(f"\nSaved comparison.csv and comparison.png to {shown}")


def report(table: list[dict], presets: list[str], ours: list[dict]) -> None:
    b = np.array([r["b"] for r in table])
    a = np.array([r["authors_leakage"] for r in table])
    print(f"{len(table)} values of b compared.\n")
    print(f"{'':20s} {'mean |diff|':>11s} {'max |diff|':>10s} {'mean diff':>10s} {'r vs authors':>12s} {'trend rho':>10s}")
    rho_a = spearmanr(b, a).statistic
    print(f"{'authors':20s} {'':>11s} {'':>10s} {'':>10s} {'':>12s} {rho_a:10.3f}")
    for p in presets:
        o = np.array([r[f"{p}_leakage"] for r in table])
        diff = o - a
        r_val = pearsonr(o, a).statistic if len(table) > 2 else float("nan")
        rho = spearmanr(b, o).statistic if len(table) > 2 else float("nan")
        print(f"{p:20s} {np.abs(diff).mean():11.4f} {np.abs(diff).max():10.4f} {diff.mean():+10.4f} {r_val:12.3f} {rho:10.3f}")
    print("\nmean diff < 0 means our estimate is lower than the authors'. "
          "trend rho < 0 means leakage falls as b rises (expected).")

    lo, hi = int(b.min()), int(b.max())
    print(f"\n{'':20s} {'rel. diff':>9s} {f'leak b={lo}':>11s} {f'leak b={hi}':>11s} {'T_B range':>12s} {'T_A range':>12s}")
    print(f"{'authors':20s} {'':>9s} {a[0]:11.4f} {a[-1]:11.4f}")
    for p in presets:
        o = np.array([r[f"{p}_leakage"] for r in table])
        rel = 100 * (o - a).mean() / a.mean()
        t_b = [float(r["temperature_b_mean"]) for r in ours if r["preset"] == p]
        t_a = [float(r["temperature_a_mean"]) for r in ours if r["preset"] == p]
        print(f"{p:20s} {rel:+8.1f}% {o[0]:11.4f} {o[-1]:11.4f} "
              f"{min(t_b):5.2f}-{max(t_b):<5.2f}  {min(t_a):5.2f}-{max(t_a):<5.2f}")
    print("rel. diff = mean difference as a percentage of the authors' mean leakage. "
          "T = fitted temperature (1 = no calibration).")


def plot(table: list[dict], presets: list[str], title: str, path: Path) -> None:
    b = [r["b"] for r in table]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    ax = axes[0]
    ax.plot(b, [r["authors_leakage"] for r in table], color="#2C2C2A", marker="x", lw=2, label="Authors (published CSV)")
    for p in presets:
        color, marker, label = PRESET_STYLE.get(p, ("#888780", ".", p))
        ax.plot(b, [r[f"{p}_leakage"] for r in table], color=color, marker=marker, ms=4, lw=1.3, label=label)
    ax.set_xlabel("b (features driving the true concepts; larger b = less leakage)")
    ax.set_ylabel("estimated leakage (nats)")
    ax.set_title("Leakage vs b")
    ax.axhline(0, color="#B4B2A9", lw=0.8)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    ax.plot(b, [r["authors_nll_b"] for r in table], color="#2C2C2A", ls="-", label="Authors: judge B (sees c)")
    ax.plot(b, [r["authors_nll_a"] for r in table], color="#2C2C2A", ls="--", label="Authors: judge A (sees c_hat, c)")
    ref = "paper_replica" if "paper_replica" in presets else presets[0]
    color = PRESET_STYLE.get(ref, ("#888780",))[0]
    ax.plot(b, [r[f"{ref}_nll_b"] for r in table], color=color, ls="-", label=f"{ref}: judge B")
    ax.plot(b, [r[f"{ref}_nll_a"] for r in table], color=color, ls="--", label=f"{ref}: judge A")
    ax.set_xlabel("b")
    ax.set_ylabel("test NLL (nats)")
    ax.set_title("The two judges' test NLL")
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="a results folder made by run_synthetic_validation.py")
    parser.add_argument("--authors-csv", default=DEFAULT_AUTHORS_CSV)
    return parser.parse_args()


if __name__ == "__main__":
    main()
