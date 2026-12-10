# Research log

A dated record of what I did, what I decided and why, and what I found.

Rules:
- Add new entries at the bottom. Never rewrite old entries; if something was
  wrong, add a new entry that corrects it and say which entry it corrects.
- Every number written here must come from a committed script and a saved
  result. Give the path to the result.
- For results that matter, note the commit they were produced from (it is
  saved automatically in each result folder's `provenance.json`).

---

## 2026-12-09 (Wed): repository set-up and leakage estimator

**Goal.** Reimplement the leakage measure of Makonnen et al. (2025), Eq. 3–5,
and check it on problems where the true answer is known, before using it on
real data.

**Done.**
- Repository structure, packaging (`pyproject.toml`), pinned environment
  (`requirements.txt`), GitHub Actions test workflow.
- `src/concept_leakage/calibration.py`: temperature scaling and NLL.
- `src/concept_leakage/estimator.py`: two XGBoost judges (B sees c; A sees
  ĉ and c). Early stopping and temperature scaling on the validation split.
  Leakage = test NLL_B − NLL_A, with a paired standard error.
- `src/concept_leakage/toy.py`: toy problems with known answers
  (copy / noise / noisy_c: true leakage 0; leak: true leakage > 0, growing with α).
- `src/concept_leakage/provenance.py`: saves commit, package versions and
  arguments with every result.
- `scripts/check_estimator.py`: runs every judge preset on every toy scenario
  over many seeds.
- Tests: `pytest` passes (34 tests, about 5 seconds).

**Decisions and reasons.**
1. *Reimplemented instead of reusing the authors' code.* Their repository has
   no licence (so its code cannot be copied into this public repository), the
   synthetic-validation script crashes as written (undefined `y_zero_based`,
   `simulation_modules/experiment_runner.py` line 59), and the code is written
   for synthetic NumPy arrays, not tabular data with fixed splits. Their code is
   only run locally, for comparison.
2. *Temperature fitted by a bounded 1-D search over log T (SciPy)*, not L-BFGS
   in PyTorch. Same objective (validation NLL), different optimiser.
3. *The validation split is used for both early stopping and temperature
   fitting.* The test split is used only for the final NLLs.
4. *Standard error from paired per-sample differences on the test set.* It
   captures test-sample noise only. Training randomness is captured by
   repeating runs with different seeds.
5. *Default judges changed from XGBoost library defaults to shallow,
   regularised trees*: depth 3, min_child_weight 10, eta 0.05, subsample 0.8,
   early stopping after 50 rounds. Reason: on toy problems, deep judges overfit
   the extra ĉ columns, which pushes leakage estimates downward (see findings).
   This choice was made on toy data only, never on the real dataset, so it
   cannot have been tuned to produce a particular real-data result.

**Findings (toy problems, n = 6000, 50 seeds per scenario).**
Evidence: `results/estimator_checks/2026-12-10_42a47a2/summary.csv`


| Judge settings | Mean estimate when true leakage = 0 | Mean estimate, leak α = 1.0 | Weak leak (α = 0.3): share of runs with 95% interval above 0 |
|---|---|---|---|
| `default` (ours) | −0.007 to −0.010 (binary); −0.020 (3 classes) | +0.147 | 100% |
| `paper_validation` (≈ authors' Figure 1 settings) | −0.028 to −0.029 (binary); −0.035 (3 classes) | +0.141 | 82% |
| `paper_cbm` (≈ authors' Figure 2 settings) | about −0.001 | +0.009 | 16% |

1. With zero true leakage, estimates are slightly negative on average. This is
   a finite-sample bias: judge A pays a small price for its extra columns. Our
   defaults have about a third of the bias of XGBoost's library defaults, and
   the bias is larger with more classes. (It also shrinks with more data;
   check with `--n 20000`.)
2. With real leakage, the default judges detected it in every run, and the
   estimate grows with the amount of leakage (α = 0.3 → 1.0 → 1.5: about
   +0.05 → +0.15 → +0.16 nats).
3. *Preliminary:* the `paper_cbm` preset (eta 0.001, 100 rounds, no
   calibration) compresses every estimate towards zero, about 17× smaller at
   α = 1.0, and weak leakage is mostly missed. Both judges barely move away
   from the class prior. This supports the hypothesis that the leakage values
   in the paper's CBM experiment (Figure 2) are compressed. It is shown on toy
   data only and must be tested on the paper's own Figure 2 setting before it
   is claimed.

**Open questions.**
- Can the negative bias be corrected? Idea: a permutation baseline that
  shuffles ĉ within groups of rows with identical c. This keeps the ĉ–c
  relationship but breaks any extra link to y, giving the value expected under
  zero leakage. It works when c has few distinct patterns; real data with 17
  concepts will have many unique patterns.
- Are depth-3 judges flexible enough for the real data (about 17 concepts,
  about 400k rows)? Plan: a sensitivity check of depth 3 vs. 6 on US Accidents.
- Verify the `paper_cbm` preset line by line against the authors'
  `train_xgb_and_get_nll` function before relying on it.

**Next.** The paper's synthetic data generator (Section 2.2) and one regime of
Figure 1, compared with the authors' saved results.
