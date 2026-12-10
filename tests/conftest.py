"""Shared pytest fixtures.

The toy data generator lives in the package (concept_leakage.toy) so that the
tests and scripts/check_estimator.py use exactly the same problems.
"""

import pytest

from concept_leakage.toy import make_toy_problem


@pytest.fixture
def toy_problem():
    """Factory fixture: call toy_problem(mode=..., alpha=..., seed=...) inside a test."""
    return make_toy_problem
