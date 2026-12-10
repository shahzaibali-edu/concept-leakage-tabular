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

---

## 2026-12-10 (Thu): reproduction on my laptop, and a speed problem

**Reproduction.** Ran `python scripts/check_estimator.py --seeds 50` on my
laptop (Windows 11, Python 3.13.13, XGBoost using all threads). Results:
`results/estimator_checks/2026-12-10_42a47a2/`. All 24 rows agree with the
first run (9 Dec, Linux, 2 cores) to within 0.0007 nats, and the
`paper_cbm` and `paper_validation` rows are identical. The tiny differences
come from the thread count changing the order of floating-point sums, which
can move the early-stopping round by one. All three findings of 9 Dec hold.

**Speed problem.** The 50-seed check took 1,366 s on the laptop, against about
300 s on the 2-core Linux machine. Diagnosed with `scripts/diagnose_speed.py`
(Power mode: Best performance, charger connected):

| Measurement | Laptop (Windows 11, 22 logical cores) | Linux, 2 cores |
|---|---|---|
| Pure Python loop (core speed) | 0.126 s | 0.113 s |
| XGBoost per round, toy data, 1 thread | 0.91 ms | 0.33 ms |
| XGBoost per round, 4 threads (laptop's best) | 0.74 ms | 0.25 ms |
| XGBoost per round, 22 threads | 1.24 ms | – |
| Extra cost per round of validation | about 0.5 ms | about 0.06 ms |
| Build one DMatrix / one predict call | 1.40 / 0.23 ms | 0.34 / 0.03 ms |
| One full toy estimate (4 threads) | 0.77 s | 0.17 s |

Conclusion: the CPU is as fast per core. XGBoost's fixed costs per call and
per boosting round are 3–8× higher on Windows. On toy-sized data (3,600
training rows) these fixed costs dominate, and more than about 4 threads
makes things slower, not faster. Expected not to matter much for large
datasets, where the real computation dominates. To be checked on US
Accidents rather than assumed.

**Decision.** Added `src/concept_leakage/parallel.py` and a `--jobs` option to
`scripts/check_estimator.py`: many runs at once, each on 1 thread. Workers use
the "spawn" start method on every platform, because Linux's default ("fork")
copies running XGBoost threads and can deadlock. A `--jobs 2` run gave results
identical, row by row, to a sequential 1-thread run.

**First timing attempt: more jobs did not help.** `--seeds 6 --presets
default` (48 runs) took 22 s with 4 jobs, 21 s with 8, 25 s with 12, and 22 s
with 16. With 16 jobs each run took about 5 s instead of about 0.9 s alone, so
the processes were slowing each other down.

**Cause (bug in my code).** `n_threads=1` was passed to XGBoost training but
not to `xgb.DMatrix(...)`, which builds XGBoost's data structure 8 times per
run. DMatrix defaults to all cores, so 16 workers on a 22-thread CPU could
start hundreds of competing threads. Idle threads also keep a core busy for a
moment after each use while they wait for more work.

**Fix.**
1. `estimator.py` passes the thread limit to every DMatrix.
2. `parallel.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
   `MKL_NUM_THREADS` in worker processes, so no library inside them can
   start one thread per core.

Results after the fix are identical, row by row, to the earlier sequential
1-thread run. Also changed `provenance.py` so that `git_dirty` only flags
uncommitted changes to code (`src`, `scripts`, `configs`, `tests`,
`pyproject.toml`, `requirements.txt`), not to notes.

Timing on the laptop, `--seeds 6 --presets default` (48 runs, seconds):

| --jobs | Before fix | After fix |
|---|---|---|
| 1 (`--threads 1`) | not measured| 57 |
| 4 | 22 | 19 |
| 8 | 21 | 16 |
| 12 | 25 | 22 |
| 16 | 22 | 21 |


Short runs like these include a few seconds of start-up while the workers load
their libraries, so long experiments gain more than this table shows.

Default for small runs on this laptop: `--jobs 8`.
