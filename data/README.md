# Data

Datasets are **not** stored in this repository (size and licence). Everything in
`data/` except this file is ignored by git.

## US Accidents (used from Day 3 onwards)

- Source: Kaggle, "US Accidents (2016 - 2023)" by Sobhan Moosavi:
  https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- Licence: CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike).
- Cite:
  - Moosavi, S., Samavatian, M. H., Parthasarathy, S., Ramnath, R. (2019).
    A Countrywide Traffic Accident Dataset. arXiv:1906.05409.
  - Moosavi, S., Samavatian, M. H., Parthasarathy, S., Teodorescu, R., Ramnath, R. (2019).
    Accident Risk Prediction based on Heterogeneous Sparse Data: New Dataset and Insights.
    ACM SIGSPATIAL.

This project starts from the cleaned 500k-row stratified sample produced in my
group course project
[Road-Accident-Hotspot-Miner](https://github.com/shahzaibali-edu/Road-Accident-Hotspot-Miner)
(`cleaned_data.parquet`, 496,801 rows after de-duplication, with its stratified
80/20 `train_mask` and temporal `temporal_train_mask`).

To use it, copy that file to:

    data/cleaned_data.parquet

## Synthetic data

Generated on the fly by `src/concept_leakage/synthetic.py`; nothing to download.

## The authors' repository (for comparison only)

`scripts/compare_with_authors.py` and `scripts/check_generator_matches_authors.py`
read the authors' published results and generator from a local clone:

    git clone https://github.com/MMakonnen/leakage-cbm data/external/leakage-cbm

It lives under `data/`, so git ignores it. Their repository has no licence:
it is only run and read locally, never copied into this repository.
