"""Tests for the toy-problem generator and the provenance helper."""

import json

import numpy as np
import pytest

from concept_leakage.provenance import get_provenance
from concept_leakage.toy import MODES, make_toy_problem


@pytest.mark.parametrize("mode", MODES)
def test_toy_problem_shapes_and_disjoint_splits(mode):
    p = make_toy_problem(n=1000, k=5, n_classes=3, mode=mode, seed=0)
    assert p["c"].shape == (1000, 5) and p["c_hat"].shape == (1000, 5) and p["y"].shape == (1000,)
    assert set(np.unique(p["y"])) <= {0, 1, 2}
    all_idx = np.concatenate([p["train_idx"], p["val_idx"], p["test_idx"]])
    assert len(all_idx) == 1000 and len(np.unique(all_idx)) == 1000


def test_toy_problem_structure_is_fixed_across_seeds():
    # Different seeds give different samples, but c_hat = c exactly in copy mode.
    a, b = make_toy_problem(mode="copy", seed=0), make_toy_problem(mode="copy", seed=1)
    assert not np.array_equal(a["c"], b["c"])
    np.testing.assert_array_equal(a["c"], a["c_hat"])


def test_toy_problem_rejects_unknown_mode():
    with pytest.raises(ValueError):
        make_toy_problem(mode="banana")


def test_provenance_is_json_serialisable():
    info = get_provenance(extra={"args": {"seeds": 3}})
    json.dumps(info)
    assert {"timestamp_utc", "git_commit", "python", "packages", "args"} <= info.keys()
    assert info["packages"]["numpy"] is not None
