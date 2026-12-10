"""Tests for running experiments in parallel processes (src/concept_leakage/parallel.py)."""

import math

import pytest

from concept_leakage.parallel import resolve_threads, run_parallel


def test_parallel_results_match_sequential_and_keep_order():
    tasks = list(range(30))
    sequential = run_parallel(math.factorial, tasks, jobs=1)
    parallel = run_parallel(math.factorial, tasks, jobs=2)
    assert parallel == sequential == [math.factorial(t) for t in tasks]


def test_progress_callback_reports_every_task():
    seen = []
    run_parallel(math.sqrt, [1, 4, 9], jobs=1, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_threads_default_to_one_when_running_several_jobs():
    assert resolve_threads(jobs=8, threads=None) == 1
    assert resolve_threads(jobs=1, threads=None) is None   # one job: let XGBoost decide
    assert resolve_threads(jobs=8, threads=2) == 2          # explicit setting wins


def test_invalid_job_count_is_rejected():
    with pytest.raises(ValueError):
        run_parallel(math.sqrt, [1.0], jobs=0)
    with pytest.raises(ValueError):
        resolve_threads(jobs=0, threads=None)


def test_worker_processes_get_a_thread_cap_and_parent_is_restored():
    import os
    before = os.environ.get("OMP_NUM_THREADS")
    # os.getenv runs inside each worker and reports what that worker sees.
    seen = run_parallel(os.getenv, ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"], jobs=2)
    assert seen == ["1", "1"]
    assert os.environ.get("OMP_NUM_THREADS") == before
