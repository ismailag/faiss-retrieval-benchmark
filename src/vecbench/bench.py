"""Benchmark protocol: exact (Flat) versus HNSW search on cosine similarity.

The result file format is defined once here (``BenchmarkResult``). The CLI is its only
writer; the report and the API only read it.
"""

import gc
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, Self

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vecbench.datasets import make_dataset
from vecbench.metrics import latency_stats, recall_at_k, summarize
from vecbench.search import (
    HnswParams,
    Metric,
    Searcher,
    Vectors,
    build_index,
    make_searcher,
    mean_distance_computations,
    prepare,
)

SCHEMA_VERSION: Final = 1
MIN_RUNS = 5
LATENCY_WARMUP_QUERIES = 100

DEFINITIONS = {
    "metric": "Cosine similarity: inner product on L2-normalized vectors.",
    "ground_truth": "IndexFlatIP batch search over all base vectors (exact).",
    "recall_at_k": (
        "Mean over queries of |approximate top-k ∩ exact top-k| / k. Ids are compared as "
        "sets; a missing id (-1) counts as a miss."
    ),
    "latency_us": (
        "Wall time of one search call with one query, on one thread, measured with "
        "time.perf_counter_ns around the Python call (includes the FAISS Python binding "
        "overhead). Garbage collection is disabled during the loop. Mean and percentiles "
        "are over all queries of one run; percentiles use linear interpolation."
    ),
    "qps": "Number of queries / wall time of one batch search call over all queries.",
    "add_seconds": "Wall time of index.add (graph construction for HNSW).",
    "train_seconds": "Not applicable: IndexFlatIP and IndexHNSWFlat need no training.",
    "size_bytes": (
        "Length of faiss.serialize_index(index): vectors plus graph. Approximates the data "
        "held in memory; excludes allocator overhead and Python objects."
    ),
    "distance_computations_per_query": (
        "HNSW: mean distance evaluations per query from faiss.cvar.hnsw_stats.ndis, "
        "measured in a separate untimed pass. Flat computes n_base distances per query."
    ),
    "summary": (
        "Each measured value is reported as the median and min-max range over runs. A "
        "difference smaller than the range is not a measurable difference."
    ),
    "cache": "Warm: data in memory, one untimed warm-up pass before each timed case.",
}


class DatasetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_base: int = Field(ge=1)
    n_queries: int = Field(ge=1)
    dim: int = Field(ge=1)
    n_clusters: int = Field(ge=1)
    spread: float = Field(gt=0, allow_inf_nan=False)
    seed: int


class BenchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str
    dataset: DatasetConfig
    k: int = Field(ge=1)
    runs: int = Field(ge=MIN_RUNS)
    hnsw: list[HnswParams] = Field(min_length=1)
    ef_search: list[int] = Field(min_length=1)
    build_threads: int = Field(ge=1)
    search_threads: int = Field(ge=1)
    """Threads for the batch (throughput) search. Latency is always measured on one thread."""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.k > self.dataset.n_base:
            raise ValueError("k must not exceed dataset.n_base")
        if any(ef < self.k for ef in self.ef_search):
            raise ValueError("every ef_search value must be >= k")
        if len(set(self.ef_search)) != len(self.ef_search):
            raise ValueError("ef_search values must be unique")
        if len(set(self.hnsw)) != len(self.hnsw):
            raise ValueError("hnsw configurations must be unique")
        return self


# Probe on the full dataset (FAISS 1.16.1, i7-1265U): one HNSW build with M=32, efC=200 took
# 43 s on 1 thread and 30.5 s on 4 threads. One build thread keeps graphs reproducible at a
# small cost in total run time.
PRESETS: dict[str, BenchConfig] = {
    "smoke": BenchConfig(
        preset="smoke",
        dataset=DatasetConfig(
            n_base=5_000, n_queries=200, dim=32, n_clusters=16, spread=0.5, seed=0
        ),
        k=10,
        runs=MIN_RUNS,
        hnsw=[HnswParams(m=16, ef_construction=40)],
        ef_search=[10, 32, 128],
        build_threads=1,
        search_threads=1,
    ),
    "full": BenchConfig(
        preset="full",
        dataset=DatasetConfig(
            n_base=100_000, n_queries=1_000, dim=128, n_clusters=64, spread=0.5, seed=0
        ),
        k=10,
        runs=MIN_RUNS,
        hnsw=[HnswParams(m=m, ef_construction=ef_c) for m in (16, 32) for ef_c in (40, 200)],
        ef_search=[10, 16, 32, 64, 128, 256, 512],
        build_threads=1,
        search_threads=1,
    ),
}


class Measured(BaseModel):
    """One metric over repeated runs: per-run values with their median and range."""

    median: float
    min: float
    max: float
    values: list[float]

    @classmethod
    def of(cls, values: Sequence[float]) -> "Measured":
        s = summarize(values)
        return cls(median=s.median, min=s.min, max=s.max, values=[float(v) for v in values])


class LatencyResult(BaseModel):
    mean: Measured
    p50: Measured
    p95: Measured
    p99: Measured


class SearchCase(BaseModel):
    ef_search: int | None
    recall_at_k: Measured
    latency_us: LatencyResult
    qps: Measured
    distance_computations_per_query: Measured | None


class IndexResult(BaseModel):
    label: str
    kind: Literal["flat", "hnsw"]
    hnsw: HnswParams | None
    train_seconds: None = None
    add_seconds: Measured
    size_bytes: Measured
    searches: list[SearchCase]


class RunStep(BaseModel):
    round: int
    index: str
    ef_search: int | None


class Environment(BaseModel):
    cpu_model: str
    logical_cpus: int | None
    machine: str
    os: str
    python: str
    faiss: str
    numpy: str
    omp_default_threads: int
    build_threads: int
    search_threads: int
    latency_threads: int
    thread_env: dict[str, str | None]
    load_average_start: list[float] | None
    load_average_end: list[float] | None
    cache: str
    git_commit: str | None
    git_dirty: bool | None
    started_at: datetime
    finished_at: datetime


class BenchmarkResult(BaseModel):
    schema_version: Literal[1]
    config: BenchConfig
    environment: Environment
    definitions: dict[str, str]
    raw_vector_bytes: int
    indexes: list[IndexResult]
    run_order: list[RunStep]


def check_search_output(ids: NDArray[np.int64], n_queries: int, k: int) -> None:
    """Fail the run if a timed search did not return k valid ids for every query."""
    if ids.shape != (n_queries, k):
        raise RuntimeError(f"search returned shape {ids.shape}, expected {(n_queries, k)}")
    missing = int((ids < 0).sum())
    if missing:
        raise RuntimeError(f"search returned {missing} missing (-1) ids")


def _rotate[T](items: Sequence[T], by: int) -> list[T]:
    shift = by % len(items)
    return [*items[shift:], *items[:shift]]


def _set_threads(n: int) -> None:
    faiss.omp_set_num_threads(n)
    actual = faiss.omp_get_max_threads()
    if actual != n:
        raise RuntimeError(f"requested {n} FAISS threads, but {actual} are in effect")


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _load_average() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _label(params: HnswParams | None) -> str:
    if params is None:
        return "Flat (exact)"
    return f"HNSW M={params.m} efC={params.ef_construction}"


class _CaseRuns:
    """Per-run values collected for one (index, ef_search) case."""

    def __init__(self) -> None:
        self.recall: list[float] = []
        self.mean: list[float] = []
        self.p50: list[float] = []
        self.p95: list[float] = []
        self.p99: list[float] = []
        self.qps: list[float] = []
        self.ndis: list[float] = []

    def result(self, ef_search: int | None) -> SearchCase:
        return SearchCase(
            ef_search=ef_search,
            recall_at_k=Measured.of(self.recall),
            latency_us=LatencyResult(
                mean=Measured.of(self.mean),
                p50=Measured.of(self.p50),
                p95=Measured.of(self.p95),
                p99=Measured.of(self.p99),
            ),
            qps=Measured.of(self.qps),
            distance_computations_per_query=Measured.of(self.ndis) if self.ndis else None,
        )


def run_benchmark(
    config: BenchConfig, progress: Callable[[str], None] = lambda _: None
) -> BenchmarkResult:
    """Run every index and ef_search case ``config.runs`` times, alternating their order."""
    started_at = datetime.now(UTC)
    load_start = _load_average()
    omp_default = faiss.omp_get_max_threads()
    git_commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    git_dirty = None if status is None else status != ""

    ds = config.dataset
    data = make_dataset(
        n_base=ds.n_base,
        n_queries=ds.n_queries,
        dim=ds.dim,
        n_clusters=ds.n_clusters,
        spread=ds.spread,
        seed=ds.seed,
    )
    base = prepare(data.base, Metric.COSINE)
    queries = prepare(data.queries, Metric.COSINE)
    singles = [Vectors(queries[i : i + 1]) for i in range(len(queries))]
    nq, k = len(queries), config.k

    try:
        _set_threads(config.search_threads)
        exact = build_index(base, Metric.COSINE)
        truth = make_searcher(exact.index, k=k)(queries).ids
        check_search_output(truth, nq, k)
        del exact

        specs: list[HnswParams | None] = [None, *config.hnsw]
        add_seconds: dict[str, list[float]] = {_label(s): [] for s in specs}
        sizes: dict[str, list[float]] = {_label(s): [] for s in specs}
        cases: dict[tuple[str, int | None], _CaseRuns] = {}
        run_order: list[RunStep] = []

        for round_ in range(config.runs):
            for spec in _rotate(specs, round_):
                label = _label(spec)
                progress(f"round {round_ + 1}/{config.runs}: build {label}")
                _set_threads(config.build_threads)
                built = build_index(base, Metric.COSINE, spec)
                if built.index.ntotal != ds.n_base:
                    raise RuntimeError(f"{label} holds {built.index.ntotal} vectors")
                add_seconds[label].append(built.add_seconds)
                sizes[label].append(float(faiss.serialize_index(built.index).size))

                efs: list[int | None] = [None] if spec is None else list(config.ef_search)
                for ef in _rotate(efs, round_):
                    run_order.append(RunStep(round=round_ + 1, index=label, ef_search=ef))
                    runs = cases.setdefault((label, ef), _CaseRuns())
                    search = make_searcher(built.index, k=k, ef_search=ef)

                    _set_threads(config.search_threads)
                    search(queries)  # warm-up
                    start = time.perf_counter_ns()
                    batch = search(queries)
                    elapsed_ns = time.perf_counter_ns() - start
                    check_search_output(batch.ids, nq, k)
                    runs.qps.append(nq / (elapsed_ns / 1e9))
                    runs.recall.append(recall_at_k(batch.ids, truth, k=k))

                    _set_threads(1)
                    samples, single_ids = _time_single_queries(search, singles, k)
                    check_search_output(single_ids, nq, k)
                    stats = latency_stats(samples / 1_000.0)
                    runs.mean.append(stats.mean)
                    runs.p50.append(stats.p50)
                    runs.p95.append(stats.p95)
                    runs.p99.append(stats.p99)

                    if ef is not None:
                        runs.ndis.append(
                            mean_distance_computations(built.index, queries, k=k, ef_search=ef)
                        )
                del built
    finally:
        faiss.omp_set_num_threads(omp_default)

    indexes = [
        IndexResult(
            label=_label(spec),
            kind="flat" if spec is None else "hnsw",
            hnsw=spec,
            add_seconds=Measured.of(add_seconds[_label(spec)]),
            size_bytes=Measured.of(sizes[_label(spec)]),
            searches=[
                cases[(_label(spec), ef)].result(ef)
                for ef in ([None] if spec is None else config.ef_search)
            ],
        )
        for spec in specs
    ]
    environment = Environment(
        cpu_model=_cpu_model(),
        logical_cpus=os.cpu_count(),
        machine=platform.machine(),
        os=platform.platform(),
        python=platform.python_version(),
        faiss=faiss.__version__,
        numpy=np.__version__,
        omp_default_threads=omp_default,
        build_threads=config.build_threads,
        search_threads=config.search_threads,
        latency_threads=1,
        thread_env={
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        load_average_start=load_start,
        load_average_end=_load_average(),
        cache="warm",
        git_commit=git_commit,
        git_dirty=git_dirty,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    return BenchmarkResult(
        schema_version=SCHEMA_VERSION,
        config=config,
        environment=environment,
        definitions=DEFINITIONS,
        raw_vector_bytes=int(base.nbytes),
        indexes=indexes,
        run_order=run_order,
    )


def _time_single_queries(
    search: Searcher, singles: Sequence[Vectors], k: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Time one search call per query. Returns latencies in ns and the returned ids."""
    for query in singles[:LATENCY_WARMUP_QUERIES]:
        search(query)
    samples = np.empty(len(singles), dtype=np.float64)
    ids = np.empty((len(singles), k), dtype=np.int64)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i, query in enumerate(singles):
            start = time.perf_counter_ns()
            result = search(query)
            samples[i] = time.perf_counter_ns() - start
            ids[i] = result.ids[0]
    finally:
        if gc_was_enabled:
            gc.enable()
    return samples, ids


def write_result(result: BenchmarkResult, path: Path) -> None:
    """Write the result as JSON. The target is replaced atomically or left untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(result.model_dump_json(indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_result(path: Path) -> BenchmarkResult:
    """Read and validate a result file. Raises ``pydantic.ValidationError`` if invalid."""
    return BenchmarkResult.model_validate(json.loads(path.read_text()))
