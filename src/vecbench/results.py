"""The result file: its schema, the published results, and reading and writing them.

The format is defined once here (``BenchmarkResult``). ``vecbench.bench`` produces a result
and the CLI writes it with ``write_result``; the report and the API only read it, so they do
not depend on the benchmark runner.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vecbench.files import write_atomically
from vecbench.metrics import summarize
from vecbench.search import HnswParams, IvfParams

SCHEMA_VERSION: Final = 3
MIN_RUNS = 5
TIE_TOLERANCE = 1e-6
"""Exact scores closer than this are a tie. Duplicate vectors score exactly the same; float32
cosine scores near 1 are spaced about 6e-8 apart."""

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
    "train_seconds": (
        "Wall time of index.train: k-means clustering of the base vectors into nlist cells "
        "for IVF (FAISS trains on a seeded sample of at most 256 vectors per cell). Null for "
        "IndexFlatIP and IndexHNSWFlat, which need no training."
    ),
    "add_seconds": (
        "Wall time of index.add: graph construction for HNSW, assignment of every vector to "
        "its nearest cell for IVF."
    ),
    "build_seconds": (
        "train_seconds + add_seconds of the same run; the median and range are over these "
        "per-run totals."
    ),
    "size_bytes": (
        "Length of faiss.serialize_index(index): vectors plus graph (HNSW) or plus ids and "
        "centroids (IVF). Approximates the data held in memory; excludes allocator overhead "
        "and Python objects."
    ),
    "distance_computations_per_query": (
        "HNSW: mean distance evaluations per query from faiss.cvar.hnsw_stats.ndis. IVF: the "
        "nlist query-to-centroid distances of the exact coarse quantizer plus the mean "
        "distances to the vectors in the probed lists from faiss.cvar.indexIVF_stats.ndis. "
        "Both are measured in a separate untimed pass. Flat computes n_base distances per "
        "query."
    ),
    "missing_ids": (
        "Empty result slots (id -1) over all queries of the batch search. IVF returns them "
        "when the nprobe probed lists hold fewer than k vectors in total; they count as misses "
        "in recall. Flat and HNSW must return none: the run stops otherwise."
    ),
    "summary": (
        "Each measured value is reported as the median and min-max range over runs. A "
        "difference smaller than the range is not a measurable difference."
    ),
    "cache": "Warm: data in memory, one untimed warm-up pass before each timed case.",
    "dataset": (
        "Synthetic: a seeded Gaussian mixture. Stored: vectors imported once into a local "
        "dataset whose SHA-256 the run checks before it starts. When the run uses fewer base "
        "vectors or queries than the stored set holds, it takes a seeded random sample of each "
        "(never a prefix, which would keep any order in the source)."
    ),
    "tied_queries": (
        f"Queries whose exact k-th and (k+1)-th scores differ by at most {TIE_TOLERANCE:g}. "
        "For them the k-th true neighbor is ambiguous, so an approximate search can return an "
        "equally close vector that recall counts as a miss."
    ),
}


class SyntheticDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["synthetic"] = "synthetic"
    n_base: int = Field(ge=1)
    n_queries: int = Field(ge=1)
    dim: int = Field(ge=1)
    n_clusters: int = Field(ge=1)
    spread: float = Field(gt=0, allow_inf_nan=False)
    seed: int


class StoredDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["stored"] = "stored"
    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """The stored dataset's SHA-256 (``Manifest.sha256``): the run refuses any other data."""
    n_base: int = Field(ge=1)
    n_queries: int = Field(ge=1)
    seed: int
    """Seeds the samples taken when ``n_base`` or ``n_queries`` is below the stored count."""


DatasetConfig = Annotated[SyntheticDataset | StoredDataset, Field(discriminator="kind")]


class BenchConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str
    dataset: DatasetConfig
    k: int = Field(ge=1)
    runs: int = Field(ge=MIN_RUNS)
    hnsw: list[HnswParams] = Field(min_length=1)
    ef_search: list[int] = Field(min_length=1)
    ivf: list[IvfParams] = Field(min_length=1)
    nprobe: list[int] = Field(min_length=1)
    """The same sweep runs on every IVF build, so every value must fit the smallest nlist."""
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
        if max(p.nlist for p in self.ivf) > self.dataset.n_base:
            raise ValueError("nlist must not exceed dataset.n_base")
        smallest_nlist = min(p.nlist for p in self.ivf)
        if any(not 1 <= p <= smallest_nlist for p in self.nprobe):
            # FAISS silently searches all nlist lists for a larger nprobe: duplicate cases.
            raise ValueError("every nprobe value must be between 1 and the smallest nlist")
        if len(set(self.nprobe)) != len(self.nprobe):
            raise ValueError("nprobe values must be unique")
        if len(set(self.ivf)) != len(self.ivf):
            raise ValueError("ivf configurations must be unique")
        return self


DEFAULT_RESULTS_DIR = Path("results")
"""Published result files, relative to the repository root."""
DEFAULT_CHARTS = Path("docs/charts")
"""Chart folders of unpublished presets: one subfolder per preset."""


@dataclass(frozen=True)
class Publication:
    """A preset whose result docs/benchmarks.md, the charts and the API publish."""

    preset: str
    result_file: str
    """File name in the results folder."""
    charts: Path
    """Chart folder, relative to the repository root."""


# In the order of docs/benchmarks.md. The synthetic result keeps the paths it was first
# published under.
PUBLICATIONS: Final = (
    Publication(
        preset="glove-100", result_file="glove-100.json", charts=Path("docs/charts/glove-100")
    ),
    Publication(preset="full", result_file="benchmark.json", charts=Path("docs/charts")),
)


def is_published(preset: str) -> bool:
    return any(publication.preset == preset for publication in PUBLICATIONS)


def output_paths(preset: str) -> tuple[Path, Path]:
    """The result file and the chart folder of a preset: fixed for a published preset.

    The CLI refuses to write a published preset's file with changed runs or data, so only the
    published configuration ever lands there."""
    for publication in PUBLICATIONS:
        if publication.preset == preset:
            return DEFAULT_RESULTS_DIR / publication.result_file, publication.charts
    return DEFAULT_RESULTS_DIR / f"{preset}.json", DEFAULT_CHARTS / preset


class Measured(BaseModel):
    """One metric over repeated runs: per-run values with their median and range."""

    median: float
    min: float
    max: float
    values: list[float]

    @classmethod
    def of(cls, values: Sequence[float]) -> Self:
        s = summarize(values)
        return cls(median=s.median, min=s.min, max=s.max, values=[float(v) for v in values])

    def overlaps(self, other: "Measured") -> bool:
        """Whether the run-to-run ranges overlap: then there is no measurable difference."""
        return self.max >= other.min and self.min <= other.max


class LatencyResult(BaseModel):
    mean: Measured
    p50: Measured
    p95: Measured
    p99: Measured


class SearchCase(BaseModel):
    ef_search: int | None
    """Set for HNSW cases only."""
    nprobe: int | None
    """Set for IVF cases only."""
    recall_at_k: Measured
    missing_ids: Measured
    latency_us: LatencyResult
    qps: Measured
    distance_computations_per_query: Measured | None


IndexKind = Literal["flat", "hnsw", "ivf"]
ApproxKind = Literal["hnsw", "ivf"]
"""The approximate index families: every IndexKind but exact Flat search."""


class IndexResult(BaseModel):
    label: str
    kind: IndexKind
    hnsw: HnswParams | None
    ivf: IvfParams | None
    train_seconds: Measured | None
    """Set for IVF only: Flat and HNSW need no training."""
    add_seconds: Measured
    build_seconds: Measured
    size_bytes: Measured
    searches: list[SearchCase]

    @model_validator(mode="after")
    def _parameters_match_kind(self) -> Self:
        is_hnsw, is_ivf = self.kind == "hnsw", self.kind == "ivf"
        if (self.hnsw is not None) != is_hnsw or (self.ivf is not None) != is_ivf:
            raise ValueError(f"{self.label}: build parameters do not match kind {self.kind!r}")
        if (self.train_seconds is not None) != is_ivf:
            raise ValueError(f"{self.label}: train_seconds must be set for IVF indexes only")
        for case in self.searches:
            if (case.ef_search is not None) != is_hnsw or (case.nprobe is not None) != is_ivf:
                raise ValueError(f"{self.label}: a search parameter does not match {self.kind!r}")
        return self


class RunStep(BaseModel):
    round: int
    index: str
    ef_search: int | None
    nprobe: int | None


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


class DatasetInfo(BaseModel):
    """The vectors a run used, resolved from its configuration. Names no private origin."""

    description: str
    source: str
    """``synthetic``, or the importer of a stored dataset (for example ``ann-benchmarks``)."""
    origin: str | None
    """Public datasets only: the dataset's public name."""
    url: str | None
    license: str | None
    sha256: str | None
    """Stored datasets only: SHA-256 of the stored files."""
    stored_n_base: int | None
    """Stored datasets only: base vectors in the stored set, before any sample."""
    stored_n_queries: int | None
    n_base: int
    n_queries: int
    dim: int


class BenchmarkResult(BaseModel):
    schema_version: Literal[3]
    config: BenchConfig
    dataset: DatasetInfo
    environment: Environment
    definitions: dict[str, str]
    raw_vector_bytes: int
    tied_queries: int
    indexes: list[IndexResult]
    """Exactly one exact (Flat) index, whose search is the ground truth and the baseline."""
    run_order: list[RunStep]

    @model_validator(mode="after")
    def _one_flat_index(self) -> Self:
        if sum(index.kind == "flat" for index in self.indexes) != 1:
            raise ValueError("a result holds exactly one flat (exact) index")
        return self


def write_result(result: BenchmarkResult, path: Path) -> None:
    """Write the result as JSON. The target is replaced atomically or left untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = result.model_dump_json(indent=2) + "\n"
    write_atomically(path, lambda tmp: tmp.write_text(text))


class InvalidResultError(ValueError):
    """A result file exists but cannot be used: it is not UTF-8 JSON, it has another schema,
    or, for a published result, it holds another preset's result."""


def load_result(path: Path) -> BenchmarkResult:
    """Read and validate a result file.

    Raises ``FileNotFoundError`` if it is missing and ``InvalidResultError`` if it cannot be
    read (a folder, no permission), is not UTF-8 JSON or does not match the schema.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise
    except OSError as error:
        raise InvalidResultError(f"cannot read it: {error.strerror}") from error
    try:
        return BenchmarkResult.model_validate_json(data)
    except ValidationError as error:
        raise InvalidResultError(str(error)) from error


def load_published(results_dir: Path, publication: Publication) -> BenchmarkResult:
    """Load a published result. Raises ``FileNotFoundError`` or ``InvalidResultError``."""
    result = load_result(results_dir / publication.result_file)
    if result.config.preset != publication.preset:
        raise InvalidResultError(
            f"it holds preset {result.config.preset!r}, not {publication.preset!r}"
        )
    return result
