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

## Synthetic data (Day 2)

Generated on the fly by code in `src/concept_leakage/`; nothing to download.
