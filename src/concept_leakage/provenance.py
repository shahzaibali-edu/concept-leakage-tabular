"""Record where a result came from: code version, packages, machine, time.

Every script that produces results should save get_provenance() next to them.
Months later this answers "which code and which library versions made this
number?", which is essential for reproducing or correcting a result.
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["get_provenance"]

_PACKAGES = ("concept-leakage", "numpy", "scipy", "xgboost", "pandas", "scikit-learn", "torch")

# Paths whose uncommitted changes could change a result. The ":/" prefix makes
# git read them relative to the repository root.
CODE_PATHS = (":/src", ":/scripts", ":/configs", ":/tests", ":/pyproject.toml", ":/requirements.txt")


def get_provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable dict describing the current run.

    Keys: timestamp_utc, git_commit, git_dirty, python, platform, packages,
    command, plus anything passed in `extra` (e.g. the script's arguments).

    git_dirty=True means files that can affect results (CODE_PATHS) had
    uncommitted changes when the run started, so the commit hash alone does
    not fully describe the code that ran. Edits to notes or the README, and
    new untracked files, are ignored. Commit before producing results you
    intend to keep.
    """
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": _git_dirty(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: _version(p) for p in _PACKAGES},
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    if extra:
        info.update(extra)
    return info


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty() -> bool | None:
    status = _git(["status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS])
    return None if status is None else bool(status)
