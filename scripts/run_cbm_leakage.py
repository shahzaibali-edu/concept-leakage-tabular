"""Train concept bottleneck models on US Accidents and measure their concept leakage.

For every variant in the config (a choice of inputs x), every seed and every
CBM (joint at each lambda, plus independent), this script:
    1. trains the CBM on the cbm_train rows (cbm_val for early stopping);
    2. predicts concept probabilities c_hat for all rows;
    3. estimates leakage I(y; c_hat | c) with each judge preset, using judges
       trained on the probe rows, which the CBM never saw (cross-fitted c_hat);
    4. with the primary judge, also estimates the leakage of hard concepts
       1[c_hat > 0.5];
    5. records the CBM's own task metrics and per-concept test AUC.
Once per input set x, seed and judge it also estimates the ceiling I(x; y | c), the
information about y in the inputs beyond the true concepts. c_hat is computed
from x, so (up to estimation error) leakage cannot exceed this ceiling, and
leakage / ceiling is the share of the available bypass information that went
through the bottleneck (the paper's normalised leakage).

Keep the two meanings of "leakage" apart: this script measures CONCEPT leakage
(information bypassing the bottleneck). DATA leakage (train/test contamination)
is prevented by the split design in concept_leakage.us_accidents.

Usage (from the repository root, with the virtual environment active):
    python scripts/run_cbm_leakage.py --config configs/us_accidents/pilot_e1_e2.toml --jobs 8
Quick end-to-end check on a small subsample (about 1 minute):
    python scripts/run_cbm_leakage.py --config configs/us_accidents/pilot_e1_e2.toml --jobs 8 --smoke

Outputs, in results/us_accidents/<name>/<date>_<commit>/ (smoke runs: <name>_smoke):
    runs.csv               one row per (CBM run, judge preset)
    concept_auc.csv        one row per (CBM run, concept): test AUC
    summary.csv            mean and std over seeds per (variant, mode, lambda, judge)
    leakage_vs_lambda.png  leakage, task AUC and concept AUC against lambda
    config.toml            copy of the config used
    provenance.json        code version, package versions, arguments, timing
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from concept_leakage.us_accidents import DEFAULT_CONCEPTS, LOCATION_INPUTS, build_dataset, load_cleaned

_CACHE: dict = {}
_CACHE_SIZE = 2      # datasets kept per worker (about 100 MB each); tasks arrive grouped, so 2 is enough
SUMMARY_METRICS = ("leakage", "leakage_hard", "ceiling", "normalized_leakage", "task_auc", "task_nll",
                   "task_macro_f1", "concept_auc_mean")


# ----------------------------------------------------------------------------- worker side

def _dataset(task: dict):
    """Build each dataset once per worker process and reuse it for every task."""
    d = task["data"]
    key = (d["path"], d["split"], d["target"], tuple(d["concepts"]), tuple(task["extra_inputs"]),
           task["seed"], d["subsample"])
    if key not in _CACHE:
        while len(_CACHE) >= _CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)))           # drop the oldest
        _CACHE[key] = build_dataset(load_cleaned(d["path"]), concepts=d["concepts"], target=d["target"],
                                    split=d["split"], extra_inputs=task["extra_inputs"], seed=task["seed"],
                                    subsample=d["subsample"])
    return _CACHE[key]


def _judge(name: str, task: dict):
    return replace(PRESETS[name], seed=task["seed"], n_threads=task["threads"])


def _leakage_fields(r, prefix: str = "") -> dict:
    out = {f"{prefix}leakage": r.leakage, f"{prefix}leakage_se": r.leakage_se}
    if not prefix:
        out.update(ci95_low=r.ci95_low, ci95_high=r.ci95_high, nll_prior=r.nll_prior, nll_b=r.nll_b,
                   nll_a=r.nll_a, temperature_b=r.temperature_b, temperature_a=r.temperature_a,
                   rounds_b=r.rounds_b, rounds_a=r.rounds_a)
    return out


def _hit_cap(r, name: str) -> bool:
    cfg = PRESETS[name]
    return cfg.early_stopping_rounds is not None and max(r.rounds_a, r.rounds_b) >= cfg.max_rounds


def run_ceiling(task: dict) -> list[dict]:
    """I(x; y | c): leakage of the raw inputs x, used as the ceiling for c_hat."""
    ds = _dataset(task)
    s = ds.splits
    rows = []
    for name in task["judges"]:
        r = estimate_leakage(ds.C, ds.X, ds.y, s["probe_train"], s["probe_val"], s["test"], _judge(name, task))
        rows.append({"extra_inputs": "+".join(task["extra_inputs"]), "seed": task["seed"], "judge": name,
                     "ceiling": r.leakage, "ceiling_se": r.leakage_se, "ceiling_hit_round_cap": _hit_cap(r, name)})
    return rows


def run_cbm(task: dict) -> dict:
    """Train one CBM and measure its leakage with every judge preset."""
    import torch  # imported here so the main process stays light
    from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

    from concept_leakage.cbm import CBMConfig, predict_concepts, predict_task_proba, train_cbm

    if task["threads"] is not None:
        torch.set_num_threads(task["threads"])
    ds = _dataset(task)
    s = ds.splits
    n_classes = int(ds.y.max()) + 1
    loc = [ds.feature_names.index(c) for c in LOCATION_INPUTS]
    cfg = CBMConfig(mode=task["mode"], concept_weight=task["lam"] if task["mode"] == "joint" else 0.0,
                    seed=task["seed"], threads=task["threads"], **task["cbm"])

    t0 = time.time()
    model, history = train_cbm(ds.X, ds.C, ds.y, s["cbm_train"], s["cbm_val"], loc, n_classes, cfg)
    train_seconds = time.time() - t0
    c_hat = predict_concepts(model, ds.X)
    te = s["test"]
    proba = predict_task_proba(model, ds.X[te])
    y_te = ds.y[te]
    if n_classes == 2:
        task_auc = roc_auc_score(y_te, proba[:, 1])
    else:
        task_auc = roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
    concept_auc = [float(roc_auc_score(ds.C[te, j], c_hat[te, j])) if 0 < ds.C[te, j].mean() < 1 else math.nan
                   for j in range(ds.C.shape[1])]
    concept_acc = ((c_hat[te] > 0.5) == ds.C[te]).mean(axis=0)
    last = history["joint"] if task["mode"] == "joint" else history["encoder"]

    base = {
        "variant": task["variant"], "extra_inputs": "+".join(task["extra_inputs"]), "mode": task["mode"],
        "lambda": task["lam"] if task["mode"] == "joint" else math.nan, "seed": task["seed"],
        "task_auc": float(task_auc), "task_nll": float(log_loss(y_te, proba, labels=list(range(n_classes)))),
        "task_acc": float(accuracy_score(y_te, proba.argmax(1))),
        "task_macro_f1": float(f1_score(y_te, proba.argmax(1), average="macro")),
        "concept_auc_mean": float(np.nanmean(concept_auc)), "concept_auc_min": float(np.nanmin(concept_auc)),
        "concept_acc_mean": float(concept_acc.mean()),
        "cbm_epochs": last["epochs_run"], "cbm_best_epoch": last["best_epoch"],
        "train_seconds": round(train_seconds, 1),
    }
    rows = []
    for i, name in enumerate(task["judges"]):
        t1 = time.time()
        r = estimate_leakage(ds.C, c_hat, ds.y, s["probe_train"], s["probe_val"], te, _judge(name, task))
        row = {**base, "judge": name, **_leakage_fields(r), "hit_round_cap": _hit_cap(r, name)}
        if i == 0 and task["hard_concepts"]:
            hard = (c_hat > 0.5).astype(np.float64)
            rh = estimate_leakage(ds.C, hard, ds.y, s["probe_train"], s["probe_val"], te, _judge(name, task))
            row.update(_leakage_fields(rh, prefix="hard_"))
            row["hit_round_cap"] = row["hit_round_cap"] or _hit_cap(rh, name)
        row["judge_seconds"] = round(time.time() - t1, 1)
        rows.append(row)
    for row in rows:                              # rename hard_leakage -> leakage_hard for readability
        if "hard_leakage" in row:
            row["leakage_hard"] = row.pop("hard_leakage")
            row["leakage_hard_se"] = row.pop("hard_leakage_se")
    concepts = [{"variant": task["variant"], "mode": task["mode"], "lambda": base["lambda"], "seed": task["seed"],
                 "concept": name, "test_auc": auc, "test_prevalence": float(ds.C[te, j].mean())}
                for j, (name, auc) in enumerate(zip(ds.concept_names, concept_auc))]
    return {"runs": rows, "concepts": concepts}


def run_task(task: dict):
    """Entry point for worker processes (must be top-level to be picklable)."""
    return run_ceiling(task) if task["kind"] == "ceiling" else run_cbm(task)


# ----------------------------------------------------------------------------- main process

def build_tasks(config: dict, args: argparse.Namespace, threads: int | None) -> list[dict]:
    dc = config["data"]
    data = {
        "path": args.data or dc["path"],
        "split": dc.get("split", "stratified"),
        "target": dc.get("target", "High_Severity"),
        "concepts": DEFAULT_CONCEPTS if dc.get("concepts", "default") == "default" else list(dc["concepts"]),
        "subsample": args.subsample if args.subsample is not None else (dc.get("subsample") or None),
    }
    cbm = {k: tuple(v) if isinstance(v, list) else v for k, v in config["cbm"].items()}
    if args.max_epochs is not None:
        cbm["max_epochs"] = args.max_epochs
    judges = list(config["judges"]["presets"])
    unknown = sorted(set(judges) - set(PRESETS))
    if unknown:
        raise SystemExit(f"Unknown judge presets {unknown}. Choose from {sorted(PRESETS)}.")
    seeds = args.seeds if args.seeds is not None else list(config["seeds"]["values"])
    common = {"data": data, "judges": judges, "threads": threads}

    tasks, ceiling_keys = [], set()
    for v in config["variant"]:
        extra = list(v.get("extra_inputs", []))
        # A variant may override CBM settings, e.g. cbm = { fourier_per_scale = 0 } for an ablation.
        v_cbm = {**cbm, **{k: tuple(x) if isinstance(x, list) else x for k, x in v.get("cbm", {}).items()}}
        for seed in seeds:
            # The ceiling depends only on x (the extra inputs) and the seed, so variants
            # that share x share it. Scheduled first: it is among the slowest tasks.
            if (tuple(extra), seed) not in ceiling_keys:
                ceiling_keys.add((tuple(extra), seed))
                tasks.append({**common, "kind": "ceiling", "extra_inputs": extra, "seed": seed})
            runs = [("joint", float(lam)) for lam in v["lambdas"]]
            if v.get("independent", True):
                runs.append(("independent", math.nan))
            for mode, lam in runs:
                tasks.append({**common, "kind": "cbm", "variant": v["name"], "extra_inputs": extra, "seed": seed,
                              "mode": mode, "lam": lam, "cbm": v_cbm,
                              "hard_concepts": bool(config["judges"].get("hard_concepts", True))})
    return tasks


def _lam_key(lam: float) -> float | None:
    """Grouping key for lambda. Independent CBMs have lambda = NaN, and NaN != NaN,
    so NaN cannot be used as a dictionary key; None can."""
    return None if math.isnan(lam) else lam


def summarise(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        key = (r["variant"], r["mode"], _lam_key(r["lambda"]), r["judge"])
        groups.setdefault(key, []).append(r)
    out = []
    for (variant, mode, lam, judge), rows in groups.items():
        row = {"variant": variant, "mode": mode, "lambda": math.nan if lam is None else lam, "judge": judge,
               "n_seeds": len(rows)}
        for m in SUMMARY_METRICS:
            vals = np.array([r.get(m, math.nan) for r in rows], dtype=float)
            ok = vals[np.isfinite(vals)]
            row[f"{m}_mean"] = float(ok.mean()) if len(ok) else math.nan
            row[f"{m}_std"] = float(ok.std(ddof=1)) if len(ok) > 1 else math.nan
        out.append(row)
    order = {v: i for i, v in enumerate(dict.fromkeys(r["variant"] for r in runs))}
    return sorted(out, key=lambda r: (order[r["variant"]], r["judge"], r["mode"] == "independent",
                                      0 if math.isnan(r["lambda"]) else r["lambda"]))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], judge: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3, fixed order
    text, muted = "#191919", "#666666"
    rows = [r for r in summary if r["judge"] == judge]
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    panels = [("leakage", "Leakage estimate (nats)"), ("task_auc", "CBM task AUC (test)"),
              ("concept_auc_mean", "Mean concept AUC (test)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, (metric, label) in zip(axes, panels):
        for v, color in zip(variants, colors):
            joint = sorted((r for r in rows if r["variant"] == v and r["mode"] == "joint"), key=lambda r: r["lambda"])
            if joint:
                lam = [r["lambda"] for r in joint]
                mean = np.array([r[f"{metric}_mean"] for r in joint])
                std = np.nan_to_num(np.array([r[f"{metric}_std"] for r in joint]))
                ax.errorbar(lam, mean, yerr=std, color=color, lw=2, marker="o", ms=5, capsize=3,
                            label=f"{v}: joint")
            ind = [r for r in rows if r["variant"] == v and r["mode"] == "independent"]
            if ind:
                m, sd = ind[0][f"{metric}_mean"], np.nan_to_num(ind[0][f"{metric}_std"])
                ax.axhline(m, color=color, lw=1.5, ls="--", label=f"{v}: independent")
                ax.axhspan(m - sd, m + sd, color=color, alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel("Concept-loss weight λ (joint CBM)", color=text)
        ax.set_title(label, color=text, fontsize=11)
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.tick_params(colors=muted)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=text)
    fig.suptitle(f"US Accidents CBMs: leakage, task and concept AUC vs λ "
                 f"(judge: {judge}; mean ± std over seeds)", color=text, fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    config = tomllib.loads(config_path.read_text())
    if args.smoke:
        args.subsample = args.subsample or 20000
        args.seeds = args.seeds or [0]
        args.max_epochs = args.max_epochs or 3
    threads = resolve_threads(args.jobs, args.threads)
    tasks = build_tasks(config, args, threads)
    n_cbm = sum(t["kind"] == "cbm" for t in tasks)
    print(f"{n_cbm} CBMs + {len(tasks) - n_cbm} ceiling estimates, {args.jobs} at a time, "
          f"{threads or 'all'} thread(s) each. Judges: {', '.join(config['judges']['presets'])}.", flush=True)

    t0 = time.time()
    results = run_parallel(run_task, tasks, jobs=args.jobs, threads_per_task=threads or 1,
                           progress=lambda d, n: print(f"  {d}/{n} done ({time.time() - t0:.0f}s)", flush=True))

    ceilings = {(r["extra_inputs"], r["seed"], r["judge"]): r
                for t, res in zip(tasks, results) if t["kind"] == "ceiling" for r in res}
    runs, concept_rows = [], []
    for t, res in zip(tasks, results):
        if t["kind"] != "cbm":
            continue
        for r in res["runs"]:
            c = ceilings[(r["extra_inputs"], r["seed"], r["judge"])]
            r.update(ceiling=c["ceiling"], ceiling_se=c["ceiling_se"],
                     normalized_leakage=r["leakage"] / c["ceiling"] if c["ceiling"] > 0 else math.nan,
                     ceiling_hit_round_cap=c["ceiling_hit_round_cap"])
            runs.append(r)
        concept_rows.extend(res["concepts"])
    summary = summarise(runs)

    name = config["name"] + ("_smoke" if args.smoke else "")
    prov = get_provenance(extra={"args": vars(args), "config_file": str(config_path), "config": config,
                                 "threads_per_run": threads, "elapsed_seconds": round(time.time() - t0, 1)})
    commit = (prov["git_commit"] or "nogit")[:7]
    out_dir = repo_root / args.out_dir / name / f"{date.today().isoformat()}_{commit}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", runs)
    write_csv(out_dir / "concept_auc.csv", concept_rows)
    write_csv(out_dir / "summary.csv", summary)
    shutil.copyfile(config_path, out_dir / "config.toml")
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    primary = config["judges"]["presets"][0]
    plot(summary, primary, out_dir / "leakage_vs_lambda.png")

    if args.smoke:
        print("\nSMOKE RUN (small subsample, 3 epochs): this only checks that the pipeline works. "
              "The numbers below are NOT results.")
    print(f"\nPrimary judge: {primary}. Mean ± std over {len(set(r['seed'] for r in runs))} seed(s). "
          "Leakage in nats; norm = leakage / ceiling I(x; y | c).")
    print(f"{'variant':10s} {'mode':11s} {'lambda':>7s} {'leakage':>17s} {'hard':>8s} {'norm':>6s} "
          f"{'ceiling':>8s} {'task AUC':>9s} {'concept AUC':>11s}")
    for r in summary:
        if r["judge"] != primary:
            continue
        lam = "-" if math.isnan(r["lambda"]) else f"{r['lambda']:g}"
        sd = r["leakage_std"]
        print(f"{r['variant']:10s} {r['mode']:11s} {lam:>7s} {r['leakage_mean']:8.4f} ± {0 if math.isnan(sd) else sd:6.4f} "
              f"{r['leakage_hard_mean']:8.4f} {r['normalized_leakage_mean']:6.2f} {r['ceiling_mean']:8.4f} "
              f"{r['task_auc_mean']:9.3f} {r['concept_auc_mean_mean']:11.3f}")
    others = [j for j in config["judges"]["presets"] if j != primary]
    if others:
        print("\nSensitivity to the judge (mean leakage per run type):")
        print(f"{'variant':10s} {'mode':11s} {'lambda':>7s} " + " ".join(f"{j:>12s}" for j in config["judges"]["presets"]))
        by_key = {(r["variant"], r["mode"], _lam_key(r["lambda"]), r["judge"]): r["leakage_mean"] for r in summary}
        for r in summary:
            if r["judge"] != primary:
                continue
            k = (r["variant"], r["mode"], _lam_key(r["lambda"]))
            lam_s = "-" if k[2] is None else f"{k[2]:g}"
            print(f"{k[0]:10s} {k[1]:11s} {lam_s:>7s} "
                  + " ".join(f"{by_key[(*k, j)]:12.4f}" for j in config["judges"]["presets"]))
    print("\nJudges that stopped at their round cap (still improving, so the estimate may be too low):")
    for j in config["judges"]["presets"]:
        rj = [r for r in runs if r["judge"] == j]
        n_leak = sum(bool(r["hit_round_cap"]) for r in rj)
        n_ceil = len({(r["extra_inputs"], r["seed"]) for r in rj if r["ceiling_hit_round_cap"]})
        n_ceil_all = len({(r["extra_inputs"], r["seed"]) for r in rj})
        flag = "  <- PRIMARY JUDGE: check before using these results" if j == primary and (n_leak or n_ceil) else ""
        print(f"  {j:10s} leakage: {n_leak} of {len(rj)} runs; ceiling: {n_ceil} of {n_ceil_all}{flag}")
    shown = out_dir.relative_to(repo_root) if out_dir.is_relative_to(repo_root) else out_dir
    print(f"\nFinished in {prov['elapsed_seconds']:.0f}s. Saved to {shown}")
    if prov["git_dirty"]:
        print("WARNING: uncommitted changes were present; commit before keeping these results.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--jobs", type=int, default=1, help="runs in parallel (8 is fastest on my laptop)")
    parser.add_argument("--threads", type=int, default=None,
                        help="threads per run (default: 1 if --jobs > 1, else all)")
    parser.add_argument("--data", default=None, help="override [data].path")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="override [seeds].values")
    parser.add_argument("--subsample", type=int, default=None, help="override [data].subsample (rows)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override [cbm].max_epochs")
    parser.add_argument("--smoke", action="store_true",
                        help="quick check: 20,000 rows, seed 0, 3 epochs, saved under <name>_smoke")
    parser.add_argument("--out-dir", default="results/us_accidents")
    return parser.parse_args()


if __name__ == "__main__":
    main()
