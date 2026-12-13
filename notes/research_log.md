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

---

## 2026-12-10 (Thu, continued): one regime of Figure 1 on the authors' exact data

**Goal.** Reproduce one regime of the paper's synthetic validation (Figure 1)
and compare it with the authors' published numbers.

**Setup.**
- Regime: XGBoost judges, n = 10,000, d = 500, k = 50, noise 0.5, J = 5,
  l = 0. All 30 b values of the authors' grid × 5 simulations = 150 datasets.
  Config: `configs/synthetic/fig1_xgb_n10000_d500_k50_noise0.5.toml`.
- Data: identical to the authors' datasets.
  - `src/concept_leakage/synthetic.py` makes the same legacy-RandomState draws
    in the same order, with the same splits and the same retry rule.
  - `authors_validation_grid()` rebuilds their seeds. All 2,160
    configurations match the mean-seed column of their results CSV.
  - `scripts/check_generator_matches_authors.py` printed ALL MATCH on my laptop
    (element-by-element comparison with their generator on 3 configurations).
- Three judge presets, run on the same datasets:
  - `paper_replica`: the authors' XGBoost settings (library defaults: eta
    0.3, 100 rounds, depth 6) plus a NumPy replica of their temperature
    fitting (PyTorch L-BFGS, lr 0.01, 50 iterations).
  - `paper_validation`: the same XGBoost settings, with the temperature
    fitted to its optimum.
  - `default`: our regularised judges.
- Run: `python scripts/run_synthetic_validation.py --config <config> --jobs 8`,
  790 s on the laptop.
- Results: `results/synthetic_validation/fig1_xgb_n10000_d500_k50_noise0.5/2026-12-10_2337333/`
  (with `comparison.csv` and `comparison.png` from `scripts/compare_with_authors.py`).

**Results** (30 b values; differences = ours − authors, in nats).

| Preset | Mean abs. diff | Max abs. diff | Mean diff | Rel. diff | r vs authors | Trend ρ (leakage vs b) | Leakage at b=51 / b=449 | Fitted T, judge B | Fitted T, judge A |
|---|---|---|---|---|---|---|---|---|---|
| Authors (published) | – | – | – | – | – | −0.950 | 0.562 / 0.178 | – | – |
| `paper_replica` | 0.006 | 0.017 | −0.001 | −0.2% | 0.998 | −0.958 | 0.572 / 0.187 | 1.17–1.19 | 1.12–1.16 |
| `paper_validation` | 0.075 | 0.104 | −0.075 | −18.1% | 0.997 | −0.969 | 0.484 / 0.146 | 2.09–6.11 | 1.51–1.92 |
| `default` | 0.067 | 0.085 | −0.067 | −16.1% | 0.998 | −0.948 | 0.478 / 0.123 | 0.97–1.08 | 1.02–1.10 |

**Findings (this regime only).**
1. *The replication succeeds.* With the authors' data and a replica of their
   pipeline, we reproduce their published leakage curve within 0.006 nats on
   average (max 0.017; r = 0.998). Both judges' test NLLs also match theirs
   closely at every b (`comparison.png`, right panel). Possible sources of the
   small remaining differences: XGBoost version (theirs is unrecorded, ours is
   3.4.1), and float32 (PyTorch) vs. float64 (our replica) in calibration.
2. *Their temperature fitting stops far from its optimum, and this inflates
   the published leakage values.*
   - Their routine leaves T at about 1.12–1.19 for both judges.
   - The optimum is 2.09–6.11 for judge B (which sees only the 50 binary
     concepts and is very overconfident) and 1.51–1.92 for judge A.
   - So judge B's NLL stays inflated much more than judge A's, and their
     difference (the leakage estimate) is too large.
   - With the same XGBoost settings and the temperature fitted to its optimum,
     estimates are 0.075 nats lower on average (18% of the authors' mean
     leakage), up to 0.104. The gap is largest at small b.
3. *Our regularised judges give nearly the same lower values* (−16%), and
   need almost no temperature correction (T ≈ 1.0–1.1). So the size of the
   correction is a property of the calibration step, not of a particular judge.
4. *The paper's qualitative claim holds in every version*: leakage falls as b
   rises (Spearman ρ between −0.95 and −0.97).

**Caveats.**
- One regime out of 24 (low noise, d = 500, k = 50, XGBoost). Whether the
  inflation holds in other regimes, and for MLP and random-forest judges, is
  untested.
- The replica of the authors' L-BFGS is NumPy code, checked against the
  algorithm but not yet against PyTorch itself. A direct test exists and is
  skipped until PyTorch is installed. The near-exact match to the authors'
  NLLs is already strong indirect evidence.
- The true leakage of these datasets is not known. Calibrated NLLs are
  tighter upper bounds on each conditional entropy, but that does not prove
  their difference is closer to the truth. The defensible statement: the
  published magnitudes depend on a calibration step that, as implemented,
  does not reach its own objective. With it converged, the estimates are
  about 18% lower in this regime, and the trend is unchanged.

**Also today.** Fixed a crash in `scripts/compare_with_authors.py` when the run
folder is given as a relative path; it happened only after both output files
were saved. The script now also reports relative differences and fitted
temperatures.

**Next.**
- Install PyTorch and confirm the L-BFGS replica against `torch.optim.LBFGS`.
- US Accidents: load the data, concept checks (E0), and the CBM.
- Later: the other Figure 1 regimes (noise 2, d = 2500, k = 200) and the
  MLP / random-forest judges; Figure 2 (the CBM experiment) with the
  `paper_cbm` preset.

---

## 2026-12-10 (Thu, evening): calibration replica checked against PyTorch

Installed PyTorch 2.15.0 (CPU). `tests/test_synthetic.py::test_lbfgs_replica_matches_pytorch_if_available`
now runs and passes: our NumPy replica of the authors' temperature fitting gives
the same temperature as `torch.optim.LBFGS(lr=0.01, max_iter=50)` to a relative
tolerance of 1e-6. This resolves caveat 2 of today's Figure 1 entry.

---

## 2026-12-10 (Thu, night): US Accidents as a CBM problem, and the concept check (E0)

**Data.** `data/cleaned_data.parquet` from my group project (496,801 rows; not in
the repository). Loaded by `src/concept_leakage/us_accidents.py`.

**Mapping.**
- **x** (14 inputs):
  - 6 weather sensors (Temperature, Humidity, Pressure, Visibility, Wind speed,
    Precipitation)
  - location (Start_Lat, Start_Lng)
  - Hour, Month and DayOfWeek as sin/cos
- **Excluded from x:**
  - every concept column
  - Source and Year (reporting confounders)
  - Distance(mi) (post-crash)

  These can be added on purpose with `extra_inputs`, as known leaks.
- **Candidate concepts** (17): the 12 road flags, Night (from Sunrise_Sunset),
  and Rain, Snow_Ice, Fog_Haze and Storm (from Weather_Category).
- **y:** High_Severity (19.5% positive).

**Decisions.**
1. Dropped the 12,585 rows whose concept values are unknown (Sunrise_Sunset or
   Weather_Category = "Unknown"), because a CBM needs a true value for every
   concept. 484,216 rows remain.
2. Splits:
   - The test set is the project's existing test split (`~train_mask`).
   - The other rows are divided, stratified by y, into cbm_train / cbm_val
     (to train the CBM) and probe_train / probe_val (to train the leakage
     judges). So the judges only ever see concept predictions for rows the
     CBM never trained on (the cross-fitting planned on 9 Dec).
3. Missing sensor values (2–7% per sensor) are filled with medians, and inputs
   are standardised, using cbm_train rows only, to avoid data leakage.
   `tests/test_us_accidents.py` checks that changing test rows leaves the
   preprocessing unchanged.
4. Concept selection rule: keep every candidate with prevalence ≥ 0.5%. This
   gives 12 concepts: Traffic_Signal, Crossing, Junction, Stop, Station,
   Amenity, Railway, Night, Rain, Snow_Ice, Fog_Haze, Storm. Dropped:
   Give_Way (0.49%), No_Exit, Traffic_Calming, Bump and Roundabout (10
   training positives; AUC about 0.52). The rule uses prevalence only, never
   severity, so it cannot steer the leakage results.

**E0 results.** Command: `python scripts/us_accidents_concept_check.py --jobs 8`.
Results: `results/us_accidents/concept_check/2026-12-10_8b5fa2e/concepts.csv`
(70 s with `--jobs 8`; identical to the third decimal to a first run on a 2-core Linux machine).
XGBoost per concept, test AUC:
1. Night and the weather concepts are almost perfectly predictable from sensors
   and time (AUC 0.95–0.997). They are closely tied to visibility,
   precipitation, temperature and hour of day.
2. The road flags are moderately predictable (AUC about 0.71–0.86 from all
   inputs), and almost all of that comes from location: location alone gives
   0.75–0.89, while weather + time alone gives only 0.57–0.64. Crashes repeat
   at the same places, so location identifies nearby points of interest.
3. 3. For all seven selected road flags, location alone beats all inputs, by
   0.02–0.08 AUC (the same holds for the dropped flags except Roundabout,
   which no input group can predict). My guess is that the trees overfit the extra sensor and time columns
   (near-identical weather readings are shared by nearby crashes at the same
   time). Untested. Consequence for the CBM: the concept encoder needs a good
   representation of location (planned: Fourier features of latitude and
   longitude) and regularisation.
4. Concept prevalence shifts over time:
   - Traffic_Signal: 17.0% (2016–2021) vs. 8.9% (2022–2023)
   - Crossing: 12.2% vs. 9.0%
   - Snow_Ice and Storm are more common in 2022–2023

   So in the temporal-shift experiment (E4), the concept distribution itself
   changes, not only how severity is reported.

**Next.** CBM in PyTorch (concept encoder with Fourier location features),
then the pilot: λ sweep (E1) and the Distance(mi) positive control (E2).

## 2026-12-10 (night): CBMs on US Accidents, and the pilot (E1, E2)

**Built.**
- `src/concept_leakage/cbm.py`: concept bottleneck model in PyTorch.
  - Encoder: MLP (2 × 256, ReLU) on x, plus random Fourier features of
    latitude/longitude (32 frequencies at each of 4 scales: 1, 4, 16, 64, in
    standardised units), giving 12 concept logits. Sigmoid gives ĉ. The task
    head (32 hidden units) sees only ĉ.
  - joint: task loss + λ · Σ_j BCE(ĉ_j, c_j). The concept losses are summed
    over the 12 concepts, as in the authors' code, so λ = 1 already gives the
    concepts 12 times the weight of one concept's mean loss.
  - independent: the encoder is trained on the concept loss only, and the head
    is trained on the true c. The encoder never receives a task gradient. A
    sequential CBM has the same encoder, so it has the same ĉ and the same
    leakage, and is not run separately.
  - Adam (lr 1e-3, weight decay 1e-5), batch 1024, at most 30 epochs, early
    stopping on cbm_val loss (patience 4), best weights restored. No class
    weights: they distort predicted probabilities, and the measure is built
    on probabilities.
- `scripts/run_cbm_leakage.py` and `configs/us_accidents/pilot_e1_e2.toml`.
  - The judges are trained on the probe rows, which the CBM never saw
    (cross-fitted ĉ). This differs from the authors' CBM experiment, where
    g_a is trained on ĉ from the CBM's own training rows.
  - Ceiling I(x; y | c) for each input set and seed: the same estimator with
    the raw x in place of ĉ. ĉ is computed from x, so in theory leakage
    cannot exceed it. Normalised leakage = leakage / ceiling.
  - Hard concepts 1[ĉ > 0.5] are also measured, with the primary judge only.
- New judge preset `tabular`: depth 6, eta 0.1, up to 5,000 rounds, early
  stopping, exact temperature scaling.
- `tests/test_cbm.py`, 10 tests. Two of them:
  - Shuffling y leaves an independent CBM's ĉ bit-identical, so its encoder
    never sees the target.
  - On a synthetic problem with a known bypass (a feature that affects y but
    no concept), a joint CBM with λ = 0.01 leaks and the independent CBM does
    not. In a development check over 4 problem seeds, joint gave 0.14–0.16
    nats and independent −0.015 to −0.004.
- Full test suite: 72 passed.

**Design checks during the build.** These were quick development runs on the
full data (seed 0, not saved in results/). They motivated two decisions. The
pilot repeats both comparisons over 3 seeds.

1. *Location encoding.* Mean test AUC of the 7 road concepts, independent CBM:
   - raw latitude/longitude: 0.627
   - with Fourier features, scales 1–64: 0.792
   - adding scale 256: 0.795

   For comparison, E0's XGBoost on all inputs gave 0.706–0.858 per flag.
   Decision: use Fourier features with scales 1–64. The pilot's `no_fourier`
   variant repeats this comparison.
2. *Judge capacity.* With the depth-3 `default` judges, the judge on raw x was
   still improving at the 2,000-round cap.

   | Judge on raw x | Ceiling (nats) | Rounds used |
   |---|---|---|
   | depth 3 (`default`) | 0.0786 | 2,000 (cap) |
   | depth 3, 10,000 rounds | 0.0839 | 4,157 |
   | depth 6, eta 0.1 | 0.0904 | 861 |
   | depth 8, eta 0.1 | 0.0901 | 336 |

   Leakage estimates on ĉ moved much less, because judges on ĉ converge
   sooner. With depth-3 judges, the λ = 0.01 CBM's leakage came out above
   the ceiling (normalised 1.05). That is impossible in theory, so the
   ceiling judge was too weak. Decision: `tabular` is the primary judge for
   US Accidents. `default` is kept as a sensitivity check, and
   `paper_cbm` (the authors' CBM-experiment settings) tests the hypothesis
   in the project notes. The script reports round-cap hits for each judge.

**Pilot (E1, E2).** Results: `results/us_accidents/pilot_e1_e2/2026-12-11_37d84dc`
(clean commit). 3 seeds. Each seed changes the cbm/probe division, the CBM's
initialisation and batch order, and the judges' subsampling. Primary judge:
`tabular`. Leakage is in nats, mean ± std over seeds. 1,032 s on the laptop
with `--jobs 8`.

| Variant | Mode | λ | Leakage | Hard ĉ | Normalised | Task AUC | Concept AUC |
|---|---|---|---|---|---|---|---|
| base | joint | 0.01 | 0.0856 ± 0.0023 | 0.0298 | 0.95 | 0.792 | 0.698 |
| base | joint | 0.03 | 0.0850 ± 0.0018 | 0.0111 | 0.94 | 0.792 | 0.775 |
| base | joint | 0.1 | 0.0838 ± 0.0015 | 0.0039 | 0.93 | 0.791 | 0.817 |
| base | joint | 0.3 | 0.0823 ± 0.0011 | 0.0017 | 0.91 | 0.787 | 0.850 |
| base | joint | 1 | 0.0678 ± 0.0023 | 0.0022 | 0.75 | 0.760 | 0.863 |
| base | joint | 3 | 0.0421 ± 0.0011 | 0.0018 | 0.47 | 0.688 | 0.867 |
| base | joint | 10 | 0.0325 ± 0.0011 | 0.0013 | 0.36 | 0.646 | 0.866 |
| base | joint | 30 | 0.0324 ± 0.0016 | 0.0011 | 0.36 | 0.634 | 0.865 |
| base | independent | – | 0.0308 ± 0.0010 | 0.0012 | 0.34 | 0.612 | 0.866 |
| distance | joint | 0.01 | 0.1169 ± 0.0019 | 0.0324 | 0.83 | 0.827 | 0.686 |
| distance | joint | 0.1 | 0.1133 ± 0.0007 | 0.0050 | 0.81 | 0.820 | 0.815 |
| distance | joint | 1 | 0.0861 ± 0.0049 | 0.0021 | 0.61 | 0.776 | 0.870 |
| distance | joint | 10 | 0.0348 ± 0.0026 | 0.0013 | 0.25 | 0.615 | 0.876 |
| distance | independent | – | 0.0331 ± 0.0022 | 0.0012 | 0.24 | 0.574 | 0.876 |
| no_fourier | independent | – | 0.0239 ± 0.0001 | 0.0001 | 0.27 | 0.507 | 0.775 |

Ceiling I(x; y | c): 0.0902 (base inputs), 0.1403 (with Distance(mi)).

Judge sensitivity (mean leakage):

| Run | tabular | default | paper_cbm |
|---|---|---|---|
| base, λ = 0.01 | 0.0856 | 0.0853 | 0.0141 |
| base, λ = 1 | 0.0678 | 0.0669 | 0.0112 |
| base, λ = 30 | 0.0324 | 0.0297 | 0.0025 |
| base, independent | 0.0308 | 0.0280 | 0.0024 |
| distance, λ = 0.01 | 0.1169 | 0.1165 | 0.0200 |
| distance, independent | 0.0331 | 0.0298 | 0.0022 |

Round-cap hits: `tabular` none; `default` 1 of 45 leakage fits and all 6
ceilings; `paper_cbm` none (it has no early stopping, so a cap hit cannot occur).

**Observations.**
1. *Leakage falls as λ rises* (E1), the direction the paper found on
   synthetic data (its Figure 2). It stays at 0.082–0.086 (91–95% of the
   ceiling) up to λ = 0.3, drops at λ = 1 and 3, and from λ = 10 it is close
   to the independent CBM. Seed std ≤ 0.0023, far smaller than these steps.
2. *Concept quality does not reveal leakage.* At λ = 1, mean concept AUC is
   0.863 against 0.866 for the independent CBM, yet leakage is 2.2× higher
   (0.068 vs 0.031) and task AUC is 0.760 vs 0.612. Task AUC falls with λ
   together with leakage; much of the joint CBM's advantage over the
   independent CBM comes with leakage. (This is a correlation across λ, not
   a proof of cause.)
3. *Positive control works* (E2). Adding Distance(mi) raises the ceiling by
   56% (0.090 → 0.140) and raises leakage where task gradients reach the
   encoder: +0.031 at λ = 0.01, +0.030 at λ = 0.1, +0.018 at λ = 1. It barely
   moves it where they are weak or absent: +0.002 at λ = 10 and for the
   independent CBM, about the size of the seed noise. The measure detects a known leak where
   the model can route it, and not where it cannot.
4. *Independent CBMs leak on these data* (0.031, 34% of the ceiling), even
   though shuffling y leaves their ĉ unchanged (test). Likely reason: here
   y ⊥ x | c fails (weather, time and place affect severity directly), and
   soft ĉ is a function of x, so it carries some of that information without
   any task training. Hard ĉ removes almost all of it (0.0012). This is
   "passive" leakage, as opposed to the "active" leakage that task gradients
   add in joint CBMs. As λ → ∞ the joint CBM approaches it from above.
5. *Hard concepts* remove nearly all leakage from λ = 0.1 on (≤ 0.005), but
   not at λ = 0.01–0.03 (0.030, 0.011). There, concept AUC is lowest
   (0.698), so the concepts themselves are being repurposed, and even their
   0/1 values carry task information.
6. *Judge choice.* `tabular` and `default` agree within 0.001 up to λ = 1.
   From λ = 3 on and for independent CBMs, `default` is 4–10% lower, and it
   hit the round cap on every ceiling, so `tabular` stays primary. Normalised leakage stays
   ≤ 0.95 with `tabular`, as theory requires.
7. *The paper's CBM-experiment judge settings shrink estimates* about 6–15×
   (larger factor at lower leakage) but keep the ordering. This supports
   the hypothesis in the project notes on real data. It is not yet a test of
   the authors' Figure 2 itself: their pipeline also trains g_a on in-sample
   ĉ, which this pilot does not replicate.
8. *Fourier features* (ablation over 3 seeds): without them, mean concept AUC
   drops from 0.866 to 0.775, and the independent CBM's task AUC falls to
   chance (0.507). Leakage is lower (0.024): a weaker encoder carries less
   information about x.
9. *Agreement with the development run* (Linux build environment, same code
   apart from small reporting changes): every leakage mean agrees within
   0.0013 nats except distance λ = 1 (0.0905 vs 0.0861, inside its seed std
   of about 0.005). The CBM numbers are expected to differ slightly, because
   PyTorch arithmetic is not identical across machines. The base ceiling also
   differs slightly (0.0897 vs 0.0902) although it involves only XGBoost, so
   XGBoost is not bit-identical across Windows and Linux here. Cause not yet
   identified; the difference is inside the seed spread (0.0888–0.0904 in the
   development run).

**Unexplained, to check later.** With Distance(mi) in x, the independent CBM
has higher concept AUC (0.876 vs 0.866) but lower task AUC (0.574 vs 0.612).
Its head is trained on true c and applied to ĉ, so a change in how ĉ is
distributed could explain this. Not checked.

**Next.** E3 (condition on Source and Year), E4 (temporal shift); test the
`paper_cbm` hypothesis on the authors' own Figure 2 setting.
