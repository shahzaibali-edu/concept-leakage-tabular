"""Tests for the US Accidents dataset builder (src/concept_leakage/us_accidents.py).

The real data is not in the repository, so these tests use a small fake table
with the same columns. They check the rules that keep the setup honest: no
concept is ever an input, known leaks only enter x on purpose, preprocessing
uses CBM-training rows only, and the splits are disjoint.
"""

import numpy as np
import pandas as pd
import pytest

from concept_leakage.us_accidents import (
    DEFAULT_CONCEPTS,
    ROAD_FLAGS,
    SENSOR_INPUTS,
    add_concepts,
    build_dataset,
)


def fake_accidents(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ID": [f"A-{i}" for i in range(n)],
        "Source": rng.choice(["Source1", "Source2", "Source3"], size=n),
        "Severity": rng.choice([1, 2, 3, 4], size=n, p=[0.05, 0.6, 0.3, 0.05]),
        "Year": rng.integers(2016, 2024, size=n),
        "Sunrise_Sunset": rng.choice(["Day", "Night", "Unknown"], size=n, p=[0.6, 0.38, 0.02]),
        "Weather_Category": rng.choice(["Clear", "Cloudy", "Rain", "Snow/Ice", "Fog/Haze", "Storm/Thunder",
                                        "Other", "Unknown"], size=n,
                                       p=[0.4, 0.3, 0.1, 0.05, 0.05, 0.04, 0.01, 0.05]),
        "Distance(mi)": rng.exponential(0.5, size=n),
        "Start_Lat": rng.uniform(25, 49, size=n),
        "Start_Lng": rng.uniform(-124, -67, size=n),
        "Hour": rng.integers(0, 24, size=n),
        "Month": rng.integers(1, 13, size=n),
        "DayOfWeek": rng.integers(0, 7, size=n),
    })
    df["High_Severity"] = (df["Severity"] >= 3).astype(int)
    df["train_mask"] = rng.uniform(size=n) < 0.8
    df["temporal_train_mask"] = df["Year"] <= 2021
    for flag in ROAD_FLAGS:
        df[flag] = rng.uniform(size=n) < 0.1
    for col in SENSOR_INPUTS:
        values = rng.normal(50, 10, size=n)
        values[rng.uniform(size=n) < 0.05] = np.nan        # some missing sensor values
        df[col] = values
    return df


@pytest.fixture
def df():
    return fake_accidents()


def test_unknown_concept_rows_are_dropped_and_concepts_derived(df):
    out, info = add_concepts(df)
    assert not out["Sunrise_Sunset"].eq("Unknown").any()
    assert not out["Weather_Category"].eq("Unknown").any()
    assert info["rows_out"] == len(out) == len(df) - info["dropped_total"]
    assert (out["Night"] == out["Sunrise_Sunset"].eq("Night")).all()
    assert (out["Snow_Ice"] == out["Weather_Category"].eq("Snow/Ice")).all()
    other = out["Weather_Category"].eq("Other")
    assert not out.loc[other, ["Rain", "Snow_Ice", "Fog_Haze", "Storm"]].any(axis=None)


def test_no_concept_and_no_known_leak_is_an_input_by_default(df):
    ds = build_dataset(df)
    forbidden = set(ds.concept_names) | {"Sunrise_Sunset", "Weather_Category", "Distance(mi)",
                                         "Source", "Year", "Severity", "High_Severity"}
    assert not forbidden & set(ds.feature_names)
    assert not any(name.startswith("Source=") for name in ds.feature_names)
    assert ds.concept_names == DEFAULT_CONCEPTS


def test_known_leaks_enter_only_when_requested(df):
    ds = build_dataset(df, extra_inputs=["Distance(mi)", "Source"])
    assert "Distance(mi)" in ds.feature_names
    assert {"Source=Source1", "Source=Source2", "Source=Source3"} <= set(ds.feature_names)
    with pytest.raises(ValueError):
        build_dataset(df, extra_inputs=["Junction"])          # a concept can never be an input


def test_splits_are_disjoint_complete_and_test_matches_project_mask(df):
    ds = build_dataset(df)
    parts = list(ds.splits.values())
    allidx = np.concatenate(parts)
    assert len(allidx) == len(np.unique(allidx)) == len(ds.y)
    data, _ = add_concepts(df)
    np.testing.assert_array_equal(ds.splits["test"], np.flatnonzero(~data["train_mask"].to_numpy()))
    temporal = build_dataset(df, split="temporal")
    assert (temporal.year[temporal.splits["test"]] >= 2022).all()
    assert (temporal.year[temporal.splits["cbm_train"]] <= 2021).all()


def test_preprocessing_uses_cbm_training_rows_only(df):
    """Changing values in test rows must not change how x is built for any other row."""
    ds = build_dataset(df)
    data, _ = add_concepts(df)
    test_ids = set(data.loc[~data["train_mask"], "ID"])
    shifted = df.copy()
    shifted.loc[shifted["ID"].isin(test_ids), SENSOR_INPUTS] += 1000.0
    ds2 = build_dataset(shifted)
    assert ds2.info["preprocessing"]["medians"] == ds.info["preprocessing"]["medians"]
    keep = ds.splits["cbm_train"]
    np.testing.assert_allclose(ds2.X[keep], ds.X[keep])


def test_inputs_are_complete_and_standardised(df):
    ds = build_dataset(df)
    assert not np.isnan(ds.X).any()
    tr = ds.splits["cbm_train"]
    n_numeric = len(SENSOR_INPUTS) + 2
    np.testing.assert_allclose(ds.X[tr, :n_numeric].mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(ds.X[tr, :n_numeric].std(axis=0), 1, atol=1e-3)
    assert ds.feature_names[n_numeric:n_numeric + 2] == ["Hour_sin", "Hour_cos"]


def test_same_seed_same_splits(df):
    a, b = build_dataset(df, seed=3), build_dataset(df, seed=3)
    for name in a.splits:
        np.testing.assert_array_equal(a.splits[name], b.splits[name])


def test_multiclass_target_is_reencoded_to_start_at_zero(df):
    ds = build_dataset(df, target="Severity")
    assert set(np.unique(ds.y)) <= {0, 1, 2, 3}


def test_invalid_arguments_are_rejected(df):
    with pytest.raises(ValueError):
        build_dataset(df, concepts=["Banana"])
    with pytest.raises(ValueError):
        build_dataset(df, split="random")
    with pytest.raises(ValueError):
        build_dataset(df, target="Distance(mi)")
