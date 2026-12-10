"""Run many independent experiments side by side, in separate processes.

Why: one toy-sized XGBoost fit is mostly fixed overhead, and spreading it over
many threads makes it slower, not faster (see notes/research_log.md,
2026-12-10). Running several fits at once, each on one thread, uses a
multi-core CPU far better.

Each task runs in its own process, so tasks must not depend on each other and
the function must be importable (defined at the top level of a module).
Results come back in the same order as the tasks, so output files are
identical to a sequential run.

Worker processes get a thread cap through the standard environment variables
(OMP_NUM_THREADS etc.), so no library inside them quietly starts one thread
per core. Without it, 16 workers on a 22-thread CPU can create hundreds of
competing threads, and adding workers stops helping (research log, 2026-12-10).
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["THREAD_ENV_VARS", "resolve_threads", "run_parallel"]

# Environment variables that cap the threads of OpenMP (used by XGBoost) and of
# the maths libraries behind NumPy/SciPy.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def resolve_threads(jobs: int, threads: int | None) -> int | None:
    """Threads per task: 1 when several tasks run at once, unless set explicitly.

    Running N tasks that each use all cores would start N x cores threads
    competing for the same CPU, which is much slower than either alone.
    """
    if jobs < 1:
        raise ValueError("jobs must be >= 1.")
    if threads is not None:
        return threads
    return 1 if jobs > 1 else None


def run_parallel(
    fn: Callable[[T], R],
    tasks: Iterable[T],
    jobs: int = 1,
    progress: Callable[[int, int], Any] | None = None,
    threads_per_task: int = 1,
) -> list[R]:
    """Apply fn to every task, using `jobs` processes; return results in task order.

    Args:
        fn: a top-level function taking one task and returning one result.
        tasks: the inputs, one per run.
        jobs: number of processes. 1 runs everything in this process, which
            is easiest for debugging.
        progress: optional callback progress(done, total), called as results
            arrive.
        threads_per_task: thread cap set in each worker process's
            environment (only used when jobs > 1).
    """
    task_list: Sequence[T] = list(tasks)
    total = len(task_list)
    if jobs < 1:
        raise ValueError("jobs must be >= 1.")
    jobs = min(jobs, os.cpu_count() or 1, max(total, 1))

    results: list[R] = []
    if jobs == 1:
        for i, task in enumerate(task_list, start=1):
            results.append(fn(task))
            if progress:
                progress(i, total)
        return results

    # chunksize > 1 cuts the cost of sending tasks between processes.
    chunksize = max(1, total // (jobs * 8))
    # "spawn" starts each worker as a fresh Python process. It is the default
    # on Windows and macOS. On Linux the default ("fork") copies the parent,
    # including XGBoost's running threads, which can deadlock. Using spawn
    # everywhere makes the laptop, GitHub Actions and Colab behave the same.
    context = multiprocessing.get_context("spawn")
    # Workers copy the environment when they start, so the cap is set here,
    # before the pool exists, and the original values are restored afterwards.
    with _thread_cap(threads_per_task):
        with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
            for i, result in enumerate(pool.map(fn, task_list, chunksize=chunksize), start=1):
                results.append(result)
                if progress:
                    progress(i, total)
    return results


@contextmanager
def _thread_cap(threads: int) -> Iterator[None]:
    """Temporarily set THREAD_ENV_VARS to `threads` in this process's environment."""
    if threads < 1:
        raise ValueError("threads_per_task must be >= 1.")
    saved = {name: os.environ.get(name) for name in THREAD_ENV_VARS}
    try:
        for name in THREAD_ENV_VARS:
            os.environ[name] = str(threads)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
