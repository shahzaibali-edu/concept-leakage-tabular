"""US Accidents as a concept bottleneck problem: inputs x -> concepts c -> target y.

Source: cleaned_data.parquet from my group course project Road-Accident-Hotspot-Miner
(496,801 rows; stratified `train_mask` and temporal `temporal_train_mask`). See
data/README.md for the dataset licence and citation.

Mapping
-------
x (inputs, what the model sees):
    weather sensors   Temperature, Humidity, Pressure, Visibility, Wind speed, Precipitation
    location          Start_Lat, Start_Lng
    time              Hour, Month, DayOfWeek, each as sin/cos (so 23:00 is next to 00:00)
c (concepts, binary, human-readable):
    road context      flags such as Traffic_Signal, Crossing, Junction (POIs near the crash)
    lighting          Night (from Sunrise_Sunset)
    weather state     Rain, Snow_Ice, Fog_Haze, Storm (from Weather_Category, a reported
                      text field, not a function of the numeric sensors)
y (target):           High_Severity (Severity >= 3) by default

Rules that keep the setup honest
--------------------------------
- No concept column is ever an input.
- Reporting confounders (Source, Year) and the post-crash Distance(mi) are excluded
  from x. They can be added on purpose (extra_inputs) as known leaks for positive
  controls.
- Rows whose concept values are unknown (Sunrise_Sunset or Weather_Category =
  "Unknown") are dropped: a CBM needs a true value for every concept.
- Missing sensor values are filled with medians and inputs are standardised using
  statistics from the CBM's training rows only, so no information flows from
  validation or test rows into preprocessing (that would be data leakage).

Splits
------
The test rows are the project's existing test split (~train_mask, or
~temporal_train_mask). The remaining rows are divided, stratified by y, into:
    cbm_train / cbm_val      train the CBM (val for early stopping)
    probe_train / probe_val  train the two leakage judges (val for calibration)
so the judges always see concept predictions for rows the CBM never trained on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

__all__ = [
    "ROAD_FLAGS",
    "WEATHER_CONCEPTS",
    "CANDIDATE_CONCEPTS",
    "DEFAULT_CONCEPTS",
    "SENSOR_INPUTS",
    "LOCATION_INPUTS",
    "TIME_INPUTS",
    "AccidentsDataset",
    "load_cleaned",
    "add_concepts",
    "build_dataset",
]

ROAD_FLAGS = [
    "Traffic_Signal", "Crossing", "Junction", "Stop", "Station", "Amenity",
    "Railway", "Give_Way", "No_Exit", "Traffic_Calming", "Bump", "Roundabout",
]
# concept name -> Weather_Category value
WEATHER_CONCEPTS = {"Rain": "Rain", "Snow_Ice": "Snow/Ice", "Fog_Haze": "Fog/Haze", "Storm": "Storm/Thunder"}
CANDIDATE_CONCEPTS = ROAD_FLAGS + ["Night"] + list(WEATHER_CONCEPTS)

# Concepts used by default: every candidate with prevalence >= 0.5% in the data.
# Decided from prevalence alone (scripts/us_accidents_concept_check.py), before
# looking at any relation with severity. Dropped: Give_Way (0.49%), No_Exit,
# Traffic_Calming, Bump, Roundabout (15 rows in total).
DEFAULT_CONCEPTS = [
    "Traffic_Signal", "Crossing", "Junction", "Stop", "Station", "Amenity", "Railway",
    "Night", "Rain", "Snow_Ice", "Fog_Haze", "Storm",
]

SENSOR_INPUTS = ["Temperature(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)",
                 "Wind_Speed(mph)", "Precipitation(in)"]
LOCATION_INPUTS = ["Start_Lat", "Start_Lng"]
TIME_INPUTS = ["Hour", "Month", "DayOfWeek"]
_PERIODS = {"Hour": 24, "Month": 12, "DayOfWeek": 7}

# Columns that may be added to x on purpose as known leaks (positive controls).
EXTRA_NUMERIC = {"Distance(mi)", "Year"}
EXTRA_CATEGORICAL = {"Source"}

_COLUMNS = (["ID", "Source", "Severity", "High_Severity", "Year", "Sunrise_Sunset", "Weather_Category",
             "Distance(mi)", "train_mask", "temporal_train_mask"]
            + ROAD_FLAGS + SENSOR_INPUTS + LOCATION_INPUTS + TIME_INPUTS)


@dataclass
class AccidentsDataset:
    """Arrays ready for a CBM, plus the splits and a record of every choice made."""

    X: np.ndarray                      # (n, p) float32, imputed and standardised
    feature_names: list[str]
    C: np.ndarray                      # (n, k) int8 true concepts
    concept_names: list[str]
    y: np.ndarray                      # (n,) int64 target
    target: str
    splits: dict[str, np.ndarray]      # name -> row indices
    year: np.ndarray                   # metadata for later analyses (not inputs)
    source: np.ndarray
    ids: np.ndarray
    info: dict = field(default_factory=dict)


def load_cleaned(path: str | Path = "data/cleaned_data.parquet") -> pd.DataFrame:
    """Read only the columns this project uses."""
    return pd.read_parquet(path, columns=_COLUMNS)


def add_concepts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add binary Night and weather concept columns; drop rows whose concepts are unknown.

    Returns the new frame and a dict with how many rows were dropped and why.
    """
    unknown_light = df["Sunrise_Sunset"].eq("Unknown") | df["Sunrise_Sunset"].isna()
    unknown_weather = df["Weather_Category"].eq("Unknown") | df["Weather_Category"].isna()
    keep = ~(unknown_light | unknown_weather)
    out = df.loc[keep].copy()
    out["Night"] = out["Sunrise_Sunset"].eq("Night")
    for concept, category in WEATHER_CONCEPTS.items():
        out[concept] = out["Weather_Category"].eq(category)
    info = {
        "rows_in": int(len(df)),
        "dropped_unknown_sunrise_sunset": int(unknown_light.sum()),
        "dropped_unknown_weather": int(unknown_weather.sum()),
        "dropped_total": int((~keep).sum()),
        "rows_out": int(keep.sum()),
    }
    return out.reset_index(drop=True), info


def build_dataset(
    df: pd.DataFrame,
    concepts: Sequence[str] = DEFAULT_CONCEPTS,
    target: str = "High_Severity",
    split: str = "stratified",
    extra_inputs: Sequence[str] = (),
    cbm_fraction: float = 0.5,
    val_fraction: float = 0.1,
    seed: int = 0,
    subsample: int | None = None,
) -> AccidentsDataset:
    """Turn the cleaned frame into x, c, y arrays and five disjoint splits.

    Args:
        df: output of load_cleaned (concepts are added here).
        concepts: concept names, from CANDIDATE_CONCEPTS.
        target: "High_Severity" (binary) or "Severity" (re-encoded to 0..3).
        split: "stratified" (test = ~train_mask) or "temporal" (test = 2022-23).
        extra_inputs: known leaks to add to x on purpose, e.g. ["Distance(mi)"].
        cbm_fraction: share of non-test rows used to train the CBM; the rest
            trains the leakage judges.
        val_fraction: share of each part held out for validation.
        seed: controls the cbm/probe/val division (the test split is fixed).
        subsample: if set, keep this many rows (stratified by y) before
            splitting, for quick tests.
    """
    unknown = sorted(set(concepts) - set(CANDIDATE_CONCEPTS))
    if unknown:
        raise ValueError(f"Unknown concepts {unknown}. Choose from {CANDIDATE_CONCEPTS}.")
    bad_extra = sorted(set(extra_inputs) - EXTRA_NUMERIC - EXTRA_CATEGORICAL)
    if bad_extra:
        raise ValueError(f"Unsupported extra inputs {bad_extra}. Allowed: "
                         f"{sorted(EXTRA_NUMERIC | EXTRA_CATEGORICAL)}.")
    if split not in ("stratified", "temporal"):
        raise ValueError("split must be 'stratified' or 'temporal'.")

    data, info = add_concepts(df)
    if subsample is not None and subsample < len(data):
        keep, _ = train_test_split(np.arange(len(data)), train_size=subsample,
                                   stratify=data[target], random_state=seed)
        data = data.iloc[np.sort(keep)].reset_index(drop=True)
        info["subsample"] = int(subsample)

    if target == "High_Severity":
        y = data["High_Severity"].to_numpy(np.int64)
    elif target == "Severity":
        y = data["Severity"].to_numpy(np.int64) - 1          # 1..4 -> 0..3
    else:
        raise ValueError("target must be 'High_Severity' or 'Severity'.")

    # Splits: fixed test rows from the project, then a stratified division of the rest.
    is_train = data["train_mask" if split == "stratified" else "temporal_train_mask"].to_numpy(bool)
    test_idx = np.flatnonzero(~is_train)
    rest = np.flatnonzero(is_train)
    cbm_idx, probe_idx = train_test_split(rest, train_size=cbm_fraction, stratify=y[rest], random_state=seed)
    cbm_train, cbm_val = train_test_split(cbm_idx, test_size=val_fraction, stratify=y[cbm_idx], random_state=seed)
    probe_train, probe_val = train_test_split(probe_idx, test_size=val_fraction, stratify=y[probe_idx],
                                              random_state=seed)
    splits = {"cbm_train": np.sort(cbm_train), "cbm_val": np.sort(cbm_val),
              "probe_train": np.sort(probe_train), "probe_val": np.sort(probe_val),
              "test": test_idx}

    X, names, prep = _make_inputs(data, splits["cbm_train"], extra_inputs)
    C = data[list(concepts)].to_numpy(np.int8)

    info.update({
        "split": split, "target": target, "seed": seed,
        "extra_inputs": list(extra_inputs),
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "positive_rate": {k: float(y[v].mean()) if target == "High_Severity" else None for k, v in splits.items()},
        "concept_prevalence_cbm_train": {c: float(C[splits["cbm_train"], j].mean())
                                         for j, c in enumerate(concepts)},
        "preprocessing": prep,
    })
    return AccidentsDataset(
        X=X, feature_names=names, C=C, concept_names=list(concepts), y=y, target=target,
        splits=splits, year=data["Year"].to_numpy(), source=data["Source"].to_numpy(),
        ids=data["ID"].to_numpy(), info=info,
    )


def _make_inputs(data: pd.DataFrame, fit_rows: np.ndarray, extra_inputs: Sequence[str]
                 ) -> tuple[np.ndarray, list[str], dict]:
    """Build x. Medians, means and standard deviations come from fit_rows only."""
    numeric_cols = SENSOR_INPUTS + LOCATION_INPUTS + [c for c in extra_inputs if c in EXTRA_NUMERIC]
    num = data[numeric_cols].to_numpy(np.float64)
    medians = np.nanmedian(num[fit_rows], axis=0)
    missing = np.isnan(num)
    num = np.where(missing, medians, num)
    mean = num[fit_rows].mean(axis=0)
    std = num[fit_rows].std(axis=0)
    std[std == 0] = 1.0
    num = (num - mean) / std

    parts, names = [num], list(numeric_cols)
    for col in TIME_INPUTS:
        angle = 2 * np.pi * data[col].to_numpy(np.float64) / _PERIODS[col]
        parts.append(np.column_stack([np.sin(angle), np.cos(angle)]))
        names += [f"{col}_sin", f"{col}_cos"]
    for col in [c for c in extra_inputs if c in EXTRA_CATEGORICAL]:
        levels = sorted(data[col].dropna().unique())
        parts.append(np.column_stack([data[col].eq(level).to_numpy(np.float64) for level in levels]))
        names += [f"{col}={level}" for level in levels]

    X = np.hstack(parts).astype(np.float32)
    prep = {
        "fit_rows": "cbm_train",
        "medians": dict(zip(numeric_cols, medians.round(6).tolist())),
        "means": dict(zip(numeric_cols, mean.round(6).tolist())),
        "stds": dict(zip(numeric_cols, std.round(6).tolist())),
        "missing_share": dict(zip(numeric_cols, missing.mean(axis=0).round(6).tolist())),
    }
    return X, names, prep
