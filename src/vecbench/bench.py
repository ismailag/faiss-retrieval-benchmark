"""Benchmark protocol: exact (Flat) versus HNSW and IVF search on cosine similarity.

The presets and the runner. A run writes a ``vecbench.results.BenchmarkResult``; the CLI is
its only writer. A run uses synthetic vectors or a stored dataset (``vecbench.store``); it
never reads the network.
"""

import gc
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from vecbench.datasets import make_dataset
from vecbench.metrics import latency_stats, recall_at_k
from vecbench.results import (
    DEFINITIONS,
    MIN_RUNS,
    SCHEMA_VERSION,
    TIE_TOLERANCE,
    BenchConfig,
    BenchmarkResult,
    DatasetConfig,
    DatasetInfo,
    Environment,
    IndexKind,
    IndexResult,
    LatencyResult,
    Measured,
    RunStep,
    SearchCase,
    StoredDataset,
    SyntheticDataset,
)
from vecbench.search import (
    BuiltIndex,
    HnswParams,
    IvfParams,
    Metric,
    Searcher,
    Vectors,
    build_index,
    check_search_output,
    make_searcher,
    mean_distance_computations,
    prepare,
)
from vecbench.store import DEFAULT_DATA_ROOT, Manifest, StoredDatasetError, load_dataset

LATENCY_WARMUP_QUERIES = 100
LATENCY_THREADS = 1
"""Single-query latency is measured on one FAISS thread; the result records this value."""

# Probe on the full dataset (FAISS 1.16.1, i7-1265U): one HNSW build with M=32, efC=200 took
# 43 s on 1 thread and 30.5 s on 4 threads. One build thread keeps graphs reproducible at a
# small cost in total run time.
# IVF probe on the same data (1 thread, one run each): nlist 256 reached recall@10 0.997 at
# nprobe 8 and 1.000 at 16; nlist 1024 reached 0.993 at 16 and 1.000 at 32. nprobe 1 to 64
# therefore spans low recall to saturation for both builds. nlist 4096 would need 159,744
# training points (FAISS asks for 39 per cell); the data has 100,000.
PRESETS: dict[str, BenchConfig] = {
    "smoke": BenchConfig(
        preset="smoke",
        dataset=SyntheticDataset(
            n_base=5_000, n_queries=200, dim=32, n_clusters=16, spread=0.5, seed=0
        ),
        k=10,
        runs=MIN_RUNS,
        hnsw=[HnswParams(m=16, ef_construction=40)],
        ef_search=[10, 32, 128],
        ivf=[IvfParams(nlist=64)],
        nprobe=[1, 4, 16],
        build_threads=1,
        search_threads=1,
    ),
    "full": BenchConfig(
        preset="full",
        dataset=SyntheticDataset(
            n_base=100_000, n_queries=1_000, dim=128, n_clusters=64, spread=0.5, seed=0
        ),
        k=10,
        runs=MIN_RUNS,
        hnsw=[HnswParams(m=m, ef_construction=ef_c) for m in (16, 32) for ef_c in (40, 200)],
        ef_search=[10, 16, 32, 64, 128, 256, 512],
        ivf=[IvfParams(nlist=nlist) for nlist in (256, 1024)],
        nprobe=[1, 2, 4, 8, 16, 32, 64],
        build_threads=1,
        search_threads=1,
    ),
    # GloVe-100 probe (2026-12-15, same laptop, 1 build thread, one run each, 1,000 queries,
    # not a published result). HNSW M=16 efC=40: built in 173 s, recall@10 0.372 at efSearch
    # 10 and 0.885 at 1,024. M=32 efC=200: built in 1,196 s, 0.574 at efSearch 10 and 0.984 at
    # 1,024. IVF nlist 1,024: trained in 28 s, recall 0.407 at nprobe 1 and 0.989 at 256;
    # nlist 4,096: trained in 498 s, 0.330 at nprobe 1 and 0.956 at 256. So both sweeps go
    # further than for the synthetic data; nprobe 512 shows where nlist 1,024 saturates. All
    # 1,183,514 vectors are used, so the result is comparable with ann-benchmarks; one run of
    # the preset takes about 5 hours, mostly the HNSW builds.
    "glove-100": BenchConfig(
        preset="glove-100",
        dataset=StoredDataset(
            name="glove-100-angular",
            # Stored by `vecbench data import ann-benchmarks --dataset glove-100-angular`.
            sha256="bb9910c1d3a4028088b2799cd5c78ec5429d2c555b5be84b10276fdd85109e2f",
            n_base=1_183_514,
            n_queries=1_000,
            seed=0,
        ),
        k=10,
        runs=MIN_RUNS,
        hnsw=[HnswParams(m=m, ef_construction=ef_c) for m in (16, 32) for ef_c in (40, 200)],
        ef_search=[10, 16, 32, 64, 128, 256, 512, 1024],
        ivf=[IvfParams(nlist=nlist) for nlist in (1024, 4096)],
        nprobe=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        build_threads=1,
        search_threads=1,
    ),
}


def configure(
    preset: str, *, runs: int | None = None, stored: Manifest | None = None
) -> BenchConfig:
    """The configuration of ``preset``, with its run count and its data optionally replaced.

    ``stored`` replaces the preset's synthetic data with the whole stored dataset: the
    preset's sizes describe its synthetic data. Raises ``pydantic.ValidationError`` when the
    result is not a valid configuration (for example fewer than ``MIN_RUNS`` runs).
    """
    changes: dict[str, Any] = {}
    if runs is not None:
        changes["runs"] = runs
    if stored is not None:
        changes["dataset"] = StoredDataset(
            name=stored.name,
            sha256=stored.sha256,
            n_base=stored.n_base,
            n_queries=stored.n_queries,
            seed=0,
        ).model_dump()
    config = PRESETS[preset]
    return BenchConfig.model_validate({**config.model_dump(), **changes}) if changes else config


@dataclass(frozen=True)
class LoadedVectors:
    base: NDArray[np.float32]
    queries: NDArray[np.float32]
    info: DatasetInfo


def _sample(x: NDArray[np.float32], n: int, rng: np.random.Generator) -> NDArray[np.float32]:
    if n == len(x):
        return x
    rows = np.sort(rng.choice(len(x), size=n, replace=False))
    return np.ascontiguousarray(x[rows])


def load_vectors(dataset: DatasetConfig, *, data_root: Path = DEFAULT_DATA_ROOT) -> LoadedVectors:
    """Generate synthetic vectors, or load a stored dataset and sample it to the configured size.

    Raises ``FileNotFoundError`` for a dataset that was never imported, and
    ``StoredDatasetError`` when the stored files changed, have another SHA-256, or hold fewer
    vectors than configured.
    """
    if isinstance(dataset, SyntheticDataset):
        data = make_dataset(
            n_base=dataset.n_base,
            n_queries=dataset.n_queries,
            dim=dataset.dim,
            n_clusters=dataset.n_clusters,
            spread=dataset.spread,
            seed=dataset.seed,
        )
        info = DatasetInfo(
            description=(
                f"Synthetic Gaussian clusters ({dataset.n_clusters} clusters, spread "
                f"{dataset.spread}, seed {dataset.seed})"
            ),
            source="synthetic",
            origin=None,
            url=None,
            license=None,
            sha256=None,
            stored_n_base=None,
            stored_n_queries=None,
            n_base=dataset.n_base,
            n_queries=dataset.n_queries,
            dim=dataset.dim,
        )
        return LoadedVectors(base=data.base, queries=data.queries, info=info)

    stored = load_dataset(data_root, dataset.name, expect_sha256=dataset.sha256)
    manifest = stored.manifest
    if dataset.n_base > manifest.n_base or dataset.n_queries > manifest.n_queries:
        raise StoredDatasetError(
            f"dataset {dataset.name!r} holds {manifest.n_base} base vectors and "
            f"{manifest.n_queries} queries; the configuration asks for {dataset.n_base} and "
            f"{dataset.n_queries}"
        )
    base_rng, query_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(dataset.seed).spawn(2)
    )
    source = manifest.source
    described = source.origin if source.public else dataset.name
    info = DatasetInfo(
        description=f"{described} ({source.kind})",
        source=source.kind,
        origin=source.origin if source.public else None,
        url=source.url if source.public else None,
        license=source.license if source.public else None,
        sha256=manifest.sha256,
        stored_n_base=manifest.n_base,
        stored_n_queries=manifest.n_queries,
        n_base=dataset.n_base,
        n_queries=dataset.n_queries,
        dim=manifest.dim,
    )
    return LoadedVectors(
        base=_sample(stored.base, dataset.n_base, base_rng),
        queries=_sample(stored.queries, dataset.n_queries, query_rng),
        info=info,
    )


def _tied_queries(index: faiss.Index, queries: Vectors, k: int) -> int:
    """Queries whose exact k-th and (k+1)-th scores are equal within ``TIE_TOLERANCE``."""
    if index.ntotal <= k:
        return 0
    scores = make_searcher(index, k=k + 1)(queries).distances
    return int((scores[:, k - 1] - scores[:, k] <= TIE_TOLERANCE).sum())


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


IndexSpec = HnswParams | IvfParams | None
"""What to build: HNSW, IVF, or None for exact Flat search."""


def _kind(spec: IndexSpec) -> IndexKind:
    return "flat" if spec is None else spec.kind


def _label(spec: IndexSpec) -> str:
    if spec is None:
        return "Flat (exact)"
    if isinstance(spec, HnswParams):
        return f"HNSW M={spec.m} efC={spec.ef_construction}"
    return f"IVF nlist={spec.nlist}"


def _search_settings(spec: IndexSpec, config: BenchConfig) -> list[tuple[int | None, int | None]]:
    """The (ef_search, nprobe) pair of every search case on one index."""
    if isinstance(spec, HnswParams):
        return [(ef, None) for ef in config.ef_search]
    if isinstance(spec, IvfParams):
        return [(None, nprobe) for nprobe in config.nprobe]
    return [(None, None)]


class _CaseRuns:
    """Per-run values collected for one (index, search setting) case."""

    def __init__(self) -> None:
        self.recall: list[float] = []
        self.missing: list[float] = []
        self.mean: list[float] = []
        self.p50: list[float] = []
        self.p95: list[float] = []
        self.p99: list[float] = []
        self.qps: list[float] = []
        self.distance_computations: list[float] = []

    def to_search_case(self, ef_search: int | None, nprobe: int | None) -> SearchCase:
        return SearchCase(
            ef_search=ef_search,
            nprobe=nprobe,
            recall_at_k=Measured.of(self.recall),
            missing_ids=Measured.of(self.missing),
            latency_us=LatencyResult(
                mean=Measured.of(self.mean),
                p50=Measured.of(self.p50),
                p95=Measured.of(self.p95),
                p99=Measured.of(self.p99),
            ),
            qps=Measured.of(self.qps),
            distance_computations_per_query=(
                Measured.of(self.distance_computations) if self.distance_computations else None
            ),
        )


class _BuildRuns:
    """Per-run values collected for one index build, and for each of its search cases."""

    def __init__(self, spec: IndexSpec) -> None:
        self.spec = spec
        self.train: list[float] = []
        self.add: list[float] = []
        self.build: list[float] = []
        self.size: list[float] = []
        self.cases: dict[tuple[int | None, int | None], _CaseRuns] = {}

    def record_build(self, built: BuiltIndex) -> None:
        if built.train_seconds is not None:
            self.train.append(built.train_seconds)
        self.add.append(built.add_seconds)
        self.build.append((built.train_seconds or 0.0) + built.add_seconds)
        self.size.append(float(faiss.serialize_index(built.index).size))

    def to_index_result(self, config: BenchConfig) -> IndexResult:
        spec = self.spec
        return IndexResult(
            label=_label(spec),
            kind=_kind(spec),
            hnsw=spec if isinstance(spec, HnswParams) else None,
            ivf=spec if isinstance(spec, IvfParams) else None,
            train_seconds=Measured.of(self.train) if self.train else None,
            add_seconds=Measured.of(self.add),
            build_seconds=Measured.of(self.build),
            size_bytes=Measured.of(self.size),
            searches=[
                self.cases[(ef, nprobe)].to_search_case(ef, nprobe)
                for ef, nprobe in _search_settings(spec, config)
            ],
        )


def _environment(
    config: BenchConfig,
    *,
    omp_default: int,
    load_start: list[float] | None,
    git: GitState,
    started_at: datetime,
) -> Environment:
    """The machine, software and thread settings of a run that ends now."""
    return Environment(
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
        latency_threads=LATENCY_THREADS,
        thread_env={
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        load_average_start=load_start,
        load_average_end=_load_average(),
        cache="warm",
        git_commit=git.commit,
        git_dirty=git.dirty,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )


def run_benchmark(
    config: BenchConfig,
    progress: Callable[[str], None] = lambda _: None,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    git: GitState | None = None,
) -> BenchmarkResult:
    """Run every index and search setting (efSearch or nprobe) ``config.runs`` times,
    alternating their order.

    ``data_root`` holds the stored datasets; synthetic datasets do not use it. ``git`` is
    the code state to record; by default it is read when the run starts. A command that runs
    several benchmarks reads it once, before its first run writes a result file, so a later
    run does not record an earlier run's result as a change to the code.
    """
    started_at = datetime.now(UTC)
    load_start = _load_average()
    omp_default = faiss.omp_get_max_threads()
    git = git or read_git_state()

    ds = config.dataset
    data = load_vectors(ds, data_root=data_root)
    base = prepare(data.base, Metric.COSINE)
    queries = prepare(data.queries, Metric.COSINE)
    dataset_info = data.info
    # Only the normalized copies are searched; keeping the raw vectors (473 MB for GloVe-100)
    # would only add memory pressure during the timed searches.
    del data
    singles = [Vectors(queries[i : i + 1]) for i in range(len(queries))]
    nq, k = len(queries), config.k

    try:
        _set_threads(config.search_threads)
        exact = build_index(base, Metric.COSINE)
        truth = make_searcher(exact.index, k=k)(queries).ids
        check_search_output(truth, nq, k)
        tied_queries = _tied_queries(exact.index, queries, k)
        del exact

        specs: list[IndexSpec] = [None, *config.hnsw, *config.ivf]
        builds = {_label(s): _BuildRuns(s) for s in specs}
        run_order: list[RunStep] = []

        for round_ in range(config.runs):
            for spec in _rotate(specs, round_):
                label = _label(spec)
                progress(f"round {round_ + 1}/{config.runs}: build {label}")
                _set_threads(config.build_threads)
                built = build_index(base, Metric.COSINE, spec)
                if built.index.ntotal != ds.n_base:
                    raise RuntimeError(f"{label} holds {built.index.ntotal} vectors")
                builds[label].record_build(built)
                # Only IVF may leave result slots empty; anywhere else a -1 is a bug.
                allow_missing = _kind(spec) == "ivf"

                for ef, nprobe in _rotate(_search_settings(spec, config), round_):
                    run_order.append(
                        RunStep(round=round_ + 1, index=label, ef_search=ef, nprobe=nprobe)
                    )
                    runs = builds[label].cases.setdefault((ef, nprobe), _CaseRuns())
                    search = make_searcher(built.index, k=k, ef_search=ef, nprobe=nprobe)

                    _set_threads(config.search_threads)
                    search(queries)  # warm-up
                    start = time.perf_counter_ns()
                    batch = search(queries)
                    elapsed_ns = time.perf_counter_ns() - start
                    missing = check_search_output(batch.ids, nq, k, allow_missing=allow_missing)
                    runs.qps.append(nq / (elapsed_ns / 1e9))
                    runs.recall.append(recall_at_k(batch.ids, truth, k=k))
                    runs.missing.append(float(missing))

                    _set_threads(LATENCY_THREADS)
                    samples, single_ids = _time_single_queries(search, singles, k)
                    check_search_output(single_ids, nq, k, allow_missing=allow_missing)
                    stats = latency_stats(samples / 1_000.0)
                    runs.mean.append(stats.mean)
                    runs.p50.append(stats.p50)
                    runs.p95.append(stats.p95)
                    runs.p99.append(stats.p99)

                    if spec is not None:
                        runs.distance_computations.append(
                            mean_distance_computations(
                                built.index, queries, k=k, ef_search=ef, nprobe=nprobe
                            )
                        )
                del built
    finally:
        faiss.omp_set_num_threads(omp_default)

    indexes = [builds[_label(spec)].to_index_result(config) for spec in specs]
    environment = _environment(
        config, omp_default=omp_default, load_start=load_start, git=git, started_at=started_at
    )
    return BenchmarkResult(
        schema_version=SCHEMA_VERSION,
        config=config,
        dataset=dataset_info,
        environment=environment,
        definitions=DEFINITIONS,
        raw_vector_bytes=int(base.nbytes),
        tied_queries=tied_queries,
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
