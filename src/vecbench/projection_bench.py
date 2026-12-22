"""Benchmark of 2-D and 3-D projections (t-SNE, UMAP, PCA): how much neighbourhood each map keeps.

The projections draw the playground's map of a stored dataset; nothing is ever searched on a
map. This benchmark measures each configuration on one seeded sample of a stored dataset, the
same population and the same evaluation queries for every configuration of a preset:

- Quality (``projection_quality``): neighbourhood recall, trustworthiness and continuity at
  each k, against exact FAISS search on the normalized vectors.
- Fit time: wall time of ``Projection.fit`` on the whole sample, separate from the evaluation.
- Peak memory: the peak resident set size of the run's process during the fit, minus its
  resident set size just before the fit, after the warm-up (Linux only, else null).

Each run starts a fresh process with the thread count of its projection set in the OpenMP, BLAS
and numba variables, fits a small untimed warm-up map there (imports, JIT compilation), then
the timed one. A preset runs every configuration once per round, in a fixed order, one round
per projection seed: the configurations alternate and each gets one run per seed. Each value is
reported as the median and range over the runs.
"""

import multiprocessing
import os
import platform
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Final, Literal, Self

import faiss
import numpy as np
from pydantic import BaseModel, Field

from vecbench.environment import GitState, cpu_model, load_average, read_git_state
from vecbench.files import write_atomically
from vecbench.playground import TSNE_PERPLEXITY, TSNE_THREADS
from vecbench.projection import (
    ParamValue,
    PcaProjection,
    Projection,
    TsneProjection,
    UmapProjection,
)
from vecbench.projection_quality import QUALITY_KS, evaluate
from vecbench.results import DatasetInfo, Measured
from vecbench.search import Metric, Vectors, prepare
from vecbench.store import DEFAULT_DATA_ROOT, StoredDatasetError, read_manifest, sample_dataset

SCHEMA_VERSION: Final = 1
SEEDS = (7, 11, 23, 31, 47)
"""Projection seeds: one round of runs each."""
SAMPLE_SEED = 7
"""The sample's seed: the playground's default seed, so the 3,000-vector preset measures the
playground's default population."""
WARMUP_ROWS = 200
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
GLOVE_NAME = "glove-100-angular"
GLOVE_SHA256 = "bb9910c1d3a4028088b2799cd5c78ec5429d2c555b5be84b10276fdd85109e2f"
"""Stored by ``vecbench data import ann-benchmarks --dataset glove-100-angular``."""

DEFINITIONS = {
    "population": (
        "One seeded random sample of the stored base vectors (the playground's sample for the "
        "same seed and size), L2-normalized. Every configuration of a preset maps the same rows."
    ),
    "queries": "The first n_queries rows of the sample (a random subset), each left out of its "
    "own neighbors in both spaces; only its own row is left out.",
    "ground_truth": "Exact FAISS search: IndexFlatIP (cosine) on the normalized vectors, "
    "IndexFlatL2 (Euclidean) on the map. Independent of the HNSW and IVF indexes under test.",
    "recall": "Neighbourhood recall@k: mean over queries of |N_vectors(q, k) ∩ N_map(q, k)| / k.",
    "trustworthiness": (
        "Trustworthiness@k (Venna and Kaski): 1 - 2 / (Q k (2N - 3k - 1)) * sum over queries of "
        "(rank in the vectors' space - k) for each of the k nearest dots that is not one of the k "
        "true neighbors. Ranks start at 1 among the N - 1 other rows. Defined for k < N / 2."
    ),
    "continuity": "Continuity@k: trustworthiness with the two spaces swapped, so it penalizes "
    "true neighbors drawn far away.",
    "fit_seconds": "Wall time of Projection.fit on the whole sample, after an untimed warm-up "
    "fit on the first warmup_rows rows in the same process. Excludes the evaluation.",
    "peak_rss_growth_mib": (
        "The fit's peak memory: VmHWM of the run's process after the fit minus its VmRSS before "
        "the fit. The peak mark is reset (/proc/self/clear_refs) after the warm-up, so library "
        "imports, numba compilation and the warm-up fit are not counted; the sample was loaded "
        "before. Null where Linux /proc is missing."
    ),
    "threads": "OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMBA_NUM_THREADS of "
    "the run's process, and the projection's own thread count (openTSNE n_jobs).",
    "summary": "Median and min-max range over the runs, one per projection seed. A difference "
    "smaller than the range is not a measurable difference.",
}


@dataclass(frozen=True)
class ProjectionPreset:
    n_points: int
    projections: tuple[Projection, ...]
    dims: tuple[int, ...]
    seeds: tuple[int, ...]
    n_queries: int | None
    """Evaluation queries; None for every row of the sample."""


def _tsne_grid() -> tuple[Projection, ...]:
    current = TsneProjection(perplexity=TSNE_PERPLEXITY, threads=TSNE_THREADS)
    tuned = tuple(
        TsneProjection(perplexity=p, threads=TSNE_THREADS, n_iter=750) for p in (5, 10, 15, 30, 50)
    )
    return (current, *tuned)


def _umap_grid() -> tuple[Projection, ...]:
    return tuple(
        UmapProjection(n_neighbors=n, min_dist=d)
        for n in (5, 10, 15, 30, 50)
        for d in (0.0, 0.1, 0.3)
    )


PRESETS: dict[str, ProjectionPreset] = {
    "smoke": ProjectionPreset(
        n_points=1_000,
        projections=(
            PcaProjection(),
            TsneProjection(perplexity=30, threads=TSNE_THREADS),
            UmapProjection(n_neighbors=15, min_dist=0.1),
        ),
        dims=(2,),
        seeds=SEEDS[:1],
        n_queries=None,
    ),
    "glove-3k": ProjectionPreset(
        n_points=3_000,
        projections=(PcaProjection(), *_tsne_grid(), *_umap_grid()),
        dims=(2, 3),
        seeds=SEEDS,
        n_queries=None,
    ),
}
PUBLISHED_PRESETS = ("glove-3k",)
"""Run on GloVe-100 (``GLOVE_NAME``, ``GLOVE_SHA256``) into ``result_path(preset)``."""


def result_path(preset: str) -> Path:
    """Where a preset's result goes by default: ``results/projection-<preset>.json``."""
    return Path("results") / f"projection-{preset}.json"


# --- result file ------------------------------------------------------------------------------


class QualityOut(BaseModel):
    k: int
    recall: float
    trustworthiness: float
    continuity: float


class RunRecord(BaseModel):
    round: int
    seed: int
    error: str | None
    """Set when the run failed; then no measurement is set."""
    fit_seconds: float | None
    eval_seconds: float | None
    peak_rss_growth_mib: float | None
    quality: list[QualityOut]


class MeasuredQuality(BaseModel):
    k: int
    recall: Measured
    trustworthiness: Measured
    continuity: Measured


class ProjectionCase(BaseModel):
    label: str
    method: str
    dim: int
    params: dict[str, ParamValue]
    threads: int
    runs: list[RunRecord]
    fit_seconds: Measured | None
    """Over the runs that did not fail; None when all failed."""
    peak_rss_growth_mib: Measured | None
    quality: list[MeasuredQuality]


class ProjectionConfig(BaseModel):
    preset: str
    dataset: str
    sha256: str
    n_points: int
    sample_seed: int
    n_queries: int
    ks: list[int]
    seeds: list[int]
    warmup_rows: int


class ProjectionEnvironment(BaseModel):
    cpu_model: str
    logical_cpus: int | None
    machine: str
    os: str
    python: str
    faiss: str
    numpy: str
    opentsne: str | None
    umap_learn: str | None
    load_average_start: list[float] | None
    load_average_end: list[float] | None
    git_commit: str | None
    git_dirty: bool | None
    started_at: datetime
    finished_at: datetime


class ProjectionBenchResult(BaseModel):
    schema_version: Literal[1]
    config: ProjectionConfig
    dataset: DatasetInfo
    environment: ProjectionEnvironment
    definitions: dict[str, str]
    cases: list[ProjectionCase]
    failed_runs: int = Field(ge=0)

    def write(self, path: Path) -> None:
        """Write the result as JSON; the target is replaced atomically or left untouched."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = self.model_dump_json(indent=2) + "\n"
        write_atomically(path, lambda tmp: tmp.write_text(text))

    @classmethod
    def read(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


# --- one run, in its own process ---------------------------------------------------------------


@dataclass(frozen=True)
class _RunRequest:
    sample_file: Path
    projection: Projection
    dim: int
    seed: int
    ks: tuple[int, ...]
    n_queries: int


def _status_mib(key: str) -> float | None:
    """One memory line of /proc/self/status (``VmRSS``, ``VmHWM``) in MiB; None elsewhere."""
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1]) / 1024
    return None


def _reset_peak_rss() -> bool:
    """Set this process's peak RSS mark (``VmHWM``) to its RSS now (Linux 4.0 and later)."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True


def _measure(request: _RunRequest) -> RunRecord:
    x = Vectors(np.load(request.sample_file))
    faiss.omp_set_num_threads(request.projection.threads)
    # The warm-up imports the projection's library and compiles its numba code; the peak mark
    # is reset after it, so the memory measured is the fit's own.
    request.projection.fit(Vectors(x[:WARMUP_ROWS]), request.dim, request.seed)
    before = _status_mib("VmRSS") if _reset_peak_rss() else None
    start = time.perf_counter()
    fitted = request.projection.fit(x, request.dim, request.seed)
    fit_seconds = time.perf_counter() - start
    peak = _status_mib("VmHWM")
    growth = None if before is None or peak is None else max(0.0, peak - before)
    start = time.perf_counter()
    quality = evaluate(x, fitted.points, ks=request.ks, n_queries=request.n_queries)
    eval_seconds = time.perf_counter() - start
    return RunRecord(
        round=0,
        seed=request.seed,
        error=None,
        fit_seconds=fit_seconds,
        eval_seconds=eval_seconds,
        peak_rss_growth_mib=growth,
        quality=[
            QualityOut(
                k=q.k, recall=q.recall, trustworthiness=q.trustworthiness, continuity=q.continuity
            )
            for q in quality.by_k
        ],
    )


def _child(request: _RunRequest, conn: Connection) -> None:
    try:
        record = _measure(request)
    except Exception:  # the parent records any failure and goes on
        conn.send(("error", traceback.format_exc(limit=-3)))
    else:
        conn.send(("ok", record.model_dump_json()))
    finally:
        conn.close()


def _run_in_fresh_process(request: _RunRequest) -> RunRecord:
    """Run one measurement in a new process with the projection's thread count."""
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(request, send))
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update({name: str(request.projection.threads) for name in THREAD_VARIABLES})
    try:
        process.start()
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    send.close()
    try:
        status, payload = receive.recv()
    except EOFError:
        status, payload = "error", "the run's process ended without a result"
    process.join()
    if status == "ok" and process.exitcode == 0:
        return RunRecord.model_validate_json(payload)
    if status == "ok":
        payload = f"the run's process exited with code {process.exitcode}"
    return RunRecord(
        round=0,
        seed=request.seed,
        error=payload,
        fit_seconds=None,
        eval_seconds=None,
        peak_rss_growth_mib=None,
        quality=[],
    )


# --- a preset ---------------------------------------------------------------------------------


LABEL_PARAMS = ("perplexity", "n_iter", "n_neighbors", "min_dist")
"""The settings that differ between the configurations of a preset; the result keeps them all."""


def _label(projection: Projection, dim: int) -> str:
    params = projection.params()
    settings = ", ".join(f"{k} {params[k]}" for k in LABEL_PARAMS if k in params)
    return f"{projection.method} {dim}-D" + (f" ({settings})" if settings else "")


def _version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _summarize_case(
    projection: Projection, dim: int, runs: list[RunRecord], ks: Sequence[int]
) -> ProjectionCase:
    done = [r for r in runs if r.error is None]

    def measured(values: list[float | None]) -> Measured | None:
        present = [v for v in values if v is not None]
        return Measured.of(present) if present else None

    quality: list[MeasuredQuality] = []
    for k in ks:
        at_k = [q for r in done for q in r.quality if q.k == k]
        if at_k:
            quality.append(
                MeasuredQuality(
                    k=k,
                    recall=Measured.of([q.recall for q in at_k]),
                    trustworthiness=Measured.of([q.trustworthiness for q in at_k]),
                    continuity=Measured.of([q.continuity for q in at_k]),
                )
            )
    return ProjectionCase(
        label=_label(projection, dim),
        method=projection.method,
        dim=dim,
        params=projection.params(),
        threads=projection.threads,
        runs=runs,
        fit_seconds=measured([r.fit_seconds for r in done]),
        peak_rss_growth_mib=measured([r.peak_rss_growth_mib for r in done]),
        quality=quality,
    )


def run_projection_bench(
    preset_name: str,
    preset: ProjectionPreset,
    *,
    dataset: str,
    expect_sha256: str | None,
    data_root: Path = DEFAULT_DATA_ROOT,
    progress: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    git: GitState | None = None,
) -> ProjectionBenchResult:
    """Run every configuration of ``preset`` on a sample of the stored ``dataset``.

    ``git`` is the code state to record; by default it is read now. Raises
    ``FileNotFoundError`` for a dataset that was never imported, and ``StoredDatasetError``
    when its files changed or have another SHA-256 than expected.
    """
    started_at, load_start = datetime.now(UTC), load_average()
    git = read_git_state() if git is None else git
    manifest = read_manifest(data_root, dataset)
    if expect_sha256 is not None and manifest.sha256 != expect_sha256:
        raise StoredDatasetError(
            f"dataset {dataset!r} has SHA-256 {manifest.sha256}, expected {expect_sha256}"
        )
    sample = sample_dataset(
        data_root, dataset, n_base=preset.n_points, n_queries=0, seed=SAMPLE_SEED
    )
    x = prepare(sample.base, Metric.COSINE)
    n_queries = len(x) if preset.n_queries is None else min(preset.n_queries, len(x))
    ks = tuple(QUALITY_KS)
    cases = [(p, dim) for p in preset.projections for dim in preset.dims]
    runs: dict[int, list[RunRecord]] = {i: [] for i in range(len(cases))}

    with tempfile.TemporaryDirectory(prefix="vecbench-projection-") as folder:
        sample_file = Path(folder) / "sample.npy"
        np.save(sample_file, x)
        for round_number, seed in enumerate(preset.seeds, start=1):
            for i, (projection, dim) in enumerate(cases):
                request = _RunRequest(sample_file, projection, dim, seed, ks, n_queries)
                record = _run_in_fresh_process(request).model_copy(update={"round": round_number})
                runs[i].append(record)
                progress(_progress_line(round_number, len(preset.seeds), projection, dim, record))

    source = manifest.source
    info = DatasetInfo(
        description=f"{source.origin if source.public else dataset} ({source.kind})",
        source=source.kind,
        origin=source.origin if source.public else None,
        url=source.url if source.public else None,
        license=source.license if source.public else None,
        sha256=manifest.sha256,
        stored_n_base=manifest.n_base,
        stored_n_queries=manifest.n_queries,
        n_base=len(x),
        n_queries=n_queries,
        dim=manifest.dim,
    )
    case_results = [
        _summarize_case(projection, dim, runs[i], ks) for i, (projection, dim) in enumerate(cases)
    ]
    return ProjectionBenchResult(
        schema_version=SCHEMA_VERSION,
        config=ProjectionConfig(
            preset=preset_name,
            dataset=dataset,
            sha256=manifest.sha256,
            n_points=len(x),
            sample_seed=SAMPLE_SEED,
            n_queries=n_queries,
            ks=list(ks),
            seeds=list(preset.seeds),
            warmup_rows=WARMUP_ROWS,
        ),
        dataset=info,
        environment=ProjectionEnvironment(
            cpu_model=cpu_model(),
            logical_cpus=os.cpu_count(),
            machine=platform.machine(),
            os=platform.platform(),
            python=platform.python_version(),
            faiss=faiss.__version__,
            numpy=np.__version__,
            opentsne=_version("opentsne"),
            umap_learn=_version("umap-learn"),
            load_average_start=load_start,
            load_average_end=load_average(),
            git_commit=git.commit,
            git_dirty=git.dirty,
            started_at=started_at,
            finished_at=datetime.now(UTC),
        ),
        definitions=DEFINITIONS,
        cases=case_results,
        failed_runs=sum(r.error is not None for c in case_results for r in c.runs),
    )


def _progress_line(
    round_number: int, rounds: int, projection: Projection, dim: int, record: RunRecord
) -> str:
    head = f"[round {round_number}/{rounds}] {_label(projection, dim)} seed {record.seed}:"
    if record.error is not None:
        return f"{head} FAILED: {record.error}"
    at10 = next((q for q in record.quality if q.k == 10), None)
    kept = f", recall@10 {at10.recall:.3f}" if at10 else ""
    return f"{head} fit {record.fit_seconds:.1f} s{kept}"


# --- report -----------------------------------------------------------------------------------


def _cell(m: Measured | None, digits: int) -> str:
    if m is None:
        return "n/a"
    return f"{m.median:.{digits}f} ({m.min:.{digits}f} to {m.max:.{digits}f})"


def report_table(result: ProjectionBenchResult) -> str:
    """A markdown table of a result: one row per configuration, medians with their ranges."""
    ks = result.config.ks
    head = (
        "| Configuration | "
        + " | ".join(f"recall@{k}" for k in ks)
        + " | trust@10 | cont@10 | fit s | threads | peak MiB | failed |"
    )
    rule = "|" + "---|" * (len(ks) + 7)
    rows = []
    for case in result.cases:
        by_k = {q.k: q for q in case.quality}
        at10 = by_k.get(10)
        failed = sum(r.error is not None for r in case.runs)
        rows.append(
            f"| {case.label} | "
            + " | ".join(_cell(by_k[k].recall if k in by_k else None, 3) for k in ks)
            + f" | {_cell(at10.trustworthiness if at10 else None, 3)}"
            + f" | {_cell(at10.continuity if at10 else None, 3)}"
            + f" | {_cell(case.fit_seconds, 2)} | {case.threads}"
            + f" | {_cell(case.peak_rss_growth_mib, 0)}"
            + f" | {failed}/{len(case.runs)} |"
        )
    env, data = result.environment, result.dataset
    caption = (
        f"{data.description}: {data.n_base:,} of {data.stored_n_base:,} vectors (sample seed "
        f"{result.config.sample_seed}), {data.dim}-D, cosine; {result.config.n_queries:,} "
        f"queries; {len(result.config.seeds)} runs (projection seeds "
        f"{', '.join(map(str, result.config.seeds))}), median (min to max). {env.cpu_model}, "
        f"{env.logical_cpus} logical CPUs, Python {env.python}, FAISS {env.faiss}, NumPy "
        f"{env.numpy}, openTSNE {env.opentsne}, umap-learn {env.umap_learn}; commit "
        f"{(env.git_commit or 'unknown')[:7]}{' (dirty)' if env.git_dirty else ''}."
    )
    return "\n".join([caption, "", head, rule, *rows]) + "\n"
