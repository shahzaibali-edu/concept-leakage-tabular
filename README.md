# Concept leakage in tabular concept bottleneck models

**Status:** work in progress, started December 2026.

## Question

Concept bottleneck models (CBMs) first predict human-readable concepts (for a
traffic accident: *is there a junction? a traffic signal? is it night? is it
raining?*) and then predict the target only from those concepts. This makes
their decisions inspectable. But the predicted concepts are probabilities, and
their exact values can carry information beyond the concepts themselves. The
model can exploit this hidden information, so the explanation no longer
reflects what the model actually uses. This is called **leakage**.

Makonnen, Vandenhirtz, Laguna and Vogt (2025) proposed an information-theoretic
measure of leakage and validated it on synthetic data. This project:

1. reimplements the measure and checks it against the paper's synthetic
   results; and
2. applies it to real tabular data: CBMs that predict accident severity from
   weather, location and time through road-context concepts (US Accidents),
   including positive controls with variables known to leak.

## Method in one line

`leakage = I(y; ĉ | c) = H(y | c) − H(y | ĉ, c)`, where each conditional
entropy is estimated by the test negative log-likelihood of a calibrated
XGBoost classifier: one that sees the true concepts `c`, and one that also sees
the predicted concepts `ĉ`. See `src/concept_leakage/estimator.py`.

## Progress

- [x] Leakage estimator with tests on problems with known answers
- [x] Paper's synthetic generator, reproducing the authors' datasets exactly (same seeds, same data)
- [x] One regime of Figure 1 compared with the authors' published results (see below)
- [x] US Accidents as a CBM problem: inputs, 12 concepts, leak-free preprocessing; concept check (E0)
- [x] CBMs in PyTorch (joint and independent), tested on a problem with a known bypass
- [x] Pilot on US Accidents: leakage across concept-loss weights λ (E1)
- [x] Positive control: post-crash `Distance(mi)` as a known leak (E2)
- [ ] What leaks? Conditioning on reporting source and year
- [ ] Does leakage predict failure under temporal shift (2022–23)?

Decisions, findings and open questions are recorded in
[`notes/research_log.md`](notes/research_log.md).

## Results so far

**Estimator checks (toy problems with known answers).** Leakage is detected in
every run when it exists. With zero true leakage the estimate is slightly
negative (a small finite-sample bias), and our regularised judges have about a
third of the bias of XGBoost's default settings.

**One regime of the paper's Figure 1, on the authors' exact datasets**
(XGBoost, n = 10,000, d = 500, k = 50, noise 0.5; 30 values of b × 5 seeds):

- A replica of the authors' pipeline reproduces their published leakage
  values within 0.006 nats on average (r = 0.998).
- Their temperature-scaling step stops far from its optimum (T ≈ 1.15 where
  the optimum is about 1.5–6). With it converged, leakage estimates are about
  18% lower in this regime.
- In every version, leakage falls as b rises, as the paper claims.

![Leakage vs b: authors vs our replica and calibrated estimates](results/synthetic_validation/fig1_xgb_n10000_d500_k50_noise0.5/2026-12-10_2337333/comparison.png)

**Pilot on US Accidents** (484,216 accidents; binary target: severity ≥ 3;
12 concepts; joint CBMs at 8 values of λ plus independent CBMs; 3 seeds;
leakage in nats, mean over seeds, all seed standard deviations ≤ 0.005):

- Leakage falls as the concept-loss weight λ rises: 0.086 at λ = 0.01
  (95% of the estimated information about severity that the inputs hold
  beyond the concepts) to 0.032 at λ = 30, close to the independent CBM (0.031).
- Concept quality alone does not reveal leakage. At λ = 1 the predicted
  concepts are almost as accurate as the independent CBM's (mean concept AUC 0.863
  vs 0.866), but leakage is more than twice as high (0.068 vs 0.031), along
  with task AUC (0.760 vs 0.612).
- Positive control: adding the post-crash `Distance(mi)` to the inputs raises
  leakage where the encoder receives task gradients (λ = 0.01: 0.086 → 0.117)
  and leaves it almost unchanged where it does not (independent: 0.031 →
  0.033).
- Independent CBMs are not leak-free on these data (0.031), most likely because
  the inputs predict severity beyond the concepts; thresholding their concepts at 0.5
  removes almost all of it (0.001).
- Judges with the settings of the paper's CBM experiment give 6–15× smaller
  estimates, with the same ordering.

![Leakage, task AUC and concept AUC vs λ](results/us_accidents/pilot_e1_e2/2026-12-11_37d84dc/leakage_vs_lambda.png)

Details, caveats and open questions: [`notes/research_log.md`](notes/research_log.md).

## Limitations

- **One sample of one dataset.** 484,216 accidents from a 500k stratified
  sample of US Accidents (2016–2023), with a binary target (severity ≥ 3),
  12 concepts, one CBM architecture and 3 seeds. Severity in this dataset
  describes the impact on traffic (delay), not injuries, and its
  distribution shifts with reporting source and year.
- **The estimates depend on the judges.** Each judge's test NLL only
  upper-bounds the true conditional entropy, so the leakage estimate is a
  difference of two bounds and can be biased in either direction (with no
  true leakage it comes out slightly negative on toy problems). The pilot
  reports three judge settings for this reason. The ceiling I(x; y | c) is
  also an estimate, and too weak a judge underestimates it.
- **Some leakage is expected on these data.** The inputs predict severity
  beyond the concepts, so even an encoder that never sees the target leaks a
  little through soft probabilities. The question studied is how leakage
  changes with training, not whether it exists.
- **Not bit-identical across machines.** Pilot results from a Windows laptop and
  a Linux machine agree closely (within about 0.001 nats for all but one
  value, which differs within its seed spread), but not exactly.

## Repository layout

```
src/concept_leakage/     the Python package
    estimator.py         two-judge leakage estimator (paper Eq. 3-5)
    calibration.py       temperature scaling and NLL
    toy.py               toy problems with known leakage (for testing)
    provenance.py        records code/package versions with every result
    parallel.py          runs independent experiments side by side
    synthetic.py         the paper's synthetic data (Section 2.2), exact replica
    us_accidents.py      US Accidents as x -> concepts -> severity, with splits
    cbm.py               concept bottleneck models (PyTorch): joint and independent
tests/                   unit tests (run with pytest)
scripts/                 experiment scripts that write to results/
configs/                 experiment configurations (TOML)
results/                 small result summaries (CSV/JSON/PNG), committed
data/                    datasets (not committed; see data/README.md)
notes/research_log.md    dated lab notebook
```

## Setup

Requires Python 3.12 or newer.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Check the estimator on toy problems (a few minutes):

```bash
python scripts/check_estimator.py --seeds 20 --jobs 8
```

`--jobs` runs several experiments at once, each on one thread. On small
datasets this is much faster than one experiment using many threads (see
`notes/research_log.md`, 2026-12-10). `python scripts/diagnose_speed.py`
shows where time goes on a given machine.

Reproduce one regime of the paper's synthetic validation (Figure 1) on the
authors' exact datasets, then compare with their published results:

```bash
git clone https://github.com/MMakonnen/leakage-cbm data/external/leakage-cbm   # once; not committed
python scripts/check_generator_matches_authors.py
python scripts/run_synthetic_validation.py --config configs/synthetic/fig1_xgb_n10000_d500_k50_noise0.5.toml --jobs 8
python scripts/compare_with_authors.py --run results/synthetic_validation/<name>/<date>_<commit>
```

Train CBMs on US Accidents and measure their concept leakage (the pilot).
Needs `data/cleaned_data.parquet` (see `data/README.md`). Run the smoke test
first (about a minute; its numbers are not results), then the pilot:

```bash
python scripts/run_cbm_leakage.py --config configs/us_accidents/pilot_e1_e2.toml --jobs 8 --smoke
python scripts/run_cbm_leakage.py --config configs/us_accidents/pilot_e1_e2.toml --jobs 8
```

## Relation to other work

- The measure: Makonnen et al. (2025), code at
  [MMakonnen/leakage-cbm](https://github.com/MMakonnen/leakage-cbm). That
  repository has no licence, so this project is an independent
  reimplementation; the authors' code is only run locally for comparison.
- The data pipeline builds on my group course project
  [Road-Accident-Hotspot-Miner](https://github.com/shahzaibali-edu/Road-Accident-Hotspot-Miner).

## References

- Makonnen, M., Vandenhirtz, M., Laguna, S., Vogt, J. E. (2025). Measuring
  Leakage in Concept-Based Methods: An Information Theoretic Approach. ICLR 2025
  Workshop on XAI4Science. arXiv:2504.09459.
- Koh, P. W., et al. (2020). Concept Bottleneck Models. ICML.
- Tancik, M., et al. (2020). Fourier Features Let Networks Learn High
  Frequency Functions in Low Dimensional Domains. NeurIPS.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of
  Modern Neural Networks. ICML.
- Moosavi, S., et al. (2019). A Countrywide Traffic Accident Dataset.
  arXiv:1906.05409.

## Licence

Code: MIT (see `LICENSE`). Data: see `data/README.md` for the dataset's own licence.
