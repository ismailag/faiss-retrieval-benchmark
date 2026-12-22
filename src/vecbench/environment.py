"""The machine, software and code state that a benchmark run records with its result."""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from vecbench.results import BenchConfig, Environment


def cpu_model() -> str:
    """The CPU's model name from /proc/cpuinfo, or what platform reports elsewhere."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def load_average() -> list[float] | None:
    """The 1, 5 and 15 minute load averages, or None where the OS has none."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _git(*args: str) -> str | None:
    """Run git with fixed arguments; None when git is missing or the command fails."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        done = subprocess.run([git, *args], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


@dataclass(frozen=True)
class GitState:
    """The code a run used: the checked-out commit, and whether tracked files differed from it.
    Both are None outside a git checkout."""

    commit: str | None
    dirty: bool | None


def read_git_state() -> GitState:
    """Read the state of the git checkout in the working directory now."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    dirty = None if status is None else status != ""
    return GitState(commit=_git("rev-parse", "HEAD"), dirty=dirty)


def describe_environment(
    config: BenchConfig,
    *,
    latency_threads: int,
    omp_default: int,
    load_start: list[float] | None,
    git: GitState,
    started_at: datetime,
) -> Environment:
    """The machine, software and thread settings of a run that ends now."""
    return Environment(
        cpu_model=cpu_model(),
        logical_cpus=os.cpu_count(),
        machine=platform.machine(),
        os=platform.platform(),
        python=platform.python_version(),
        faiss=faiss.__version__,
        numpy=np.__version__,
        omp_default_threads=omp_default,
        build_threads=config.build_threads,
        search_threads=config.search_threads,
        latency_threads=latency_threads,
        thread_env={
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        load_average_start=load_start,
        load_average_end=load_average(),
        cache="warm",
        git_commit=git.commit,
        git_dirty=git.dirty,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
