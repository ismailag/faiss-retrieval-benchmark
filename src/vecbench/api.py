"""HTTP API for the 2-D and 3-D playground and the published benchmark results.

Handlers are plain ``def`` functions, so FastAPI runs the CPU-bound FAISS work in its thread
pool instead of on the event loop. Each playground request builds its own indexes from a seed;
no index is shared between requests, so concurrent requests cannot affect each other.
There is no authentication: this is a local, single-user demo, served on 127.0.0.1 by default.
"""

import logging
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import faiss
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from vecbench import playground
from vecbench.metrics import Summary
from vecbench.playground import (
    DEFAULTS,
    DIMENSIONS,
    LIMITS,
    MIN_POINTS_PER_CELL,
    TIMING_REPEATS,
    HnswSearch,
    IvfSearch,
    PlaygroundDataset,
)
from vecbench.results import (
    PUBLICATIONS,
    BenchmarkResult,
    InvalidResultError,
    Publication,
    load_published,
)
from vecbench.search import HnswParams, IvfParams, Metric

logger = logging.getLogger(__name__)

RERUN_HINT = "Run `uv run vecbench bench --published --report` to create it."


REQUEST_FAISS_THREADS = 1
"""OpenMP threads of every playground request: one keeps HNSW builds reproducible and stops
concurrent requests from competing for every core."""


def _use_request_faiss_threads() -> None:
    """Set FAISS to ``REQUEST_FAISS_THREADS`` in the current thread.

    OpenMP thread settings are per thread, and FastAPI runs each request in a worker thread,
    so a setting made at startup would not reach the requests.
    """
    faiss.omp_set_num_threads(REQUEST_FAISS_THREADS)


def _bounded(name: str) -> Any:
    return Field(ge=LIMITS[name].min, le=LIMITS[name].max)


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class DatasetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # An integer range, not Literal[2, 3]: query strings arrive as text, and Literal does not
    # convert "3" to 3.
    dim: int = Field(
        default=2,
        ge=min(DIMENSIONS),
        le=max(DIMENSIONS),
        description="Coordinates per point and query.",
    )
    seed: int = Field(ge=0, le=2**32 - 1)
    n_points: int = _bounded("n_points")
    n_clusters: int = _bounded("n_clusters")
    spread: float = Field(ge=LIMITS["spread"].min, le=LIMITS["spread"].max, allow_inf_nan=False)

    def dataset(self) -> PlaygroundDataset:
        return PlaygroundDataset(
            seed=self.seed,
            n_points=self.n_points,
            n_clusters=self.n_clusters,
            spread=self.spread,
            dim=self.dim,
        )


class HnswSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    m: int = _bounded("m")
    ef_construction: int = _bounded("ef_construction")
    ef_search: int = _bounded("ef_search")


class IvfSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nlist: int = _bounded("nlist")
    nprobe: int = _bounded("nprobe")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetParams
    query: list[FiniteFloat] = Field(
        min_length=min(DIMENSIONS),
        max_length=max(DIMENSIONS),
        description="One coordinate per dimension of the dataset.",
    )
    k: int = _bounded("k")
    hnsw: HnswSettings | None = None
    ivf: IvfSettings | None = None

    _approx: HnswSearch | IvfSearch = PrivateAttr()

    @model_validator(mode="after")
    def _one_valid_index(self) -> Self:
        if (self.hnsw is None) == (self.ivf is None):
            raise ValueError("set exactly one of hnsw and ivf")
        if len(self.query) != self.dataset.dim:
            raise ValueError(f"query must have {self.dataset.dim} coordinates (dataset.dim)")
        if self.hnsw is not None:
            if self.hnsw.ef_search < self.k:
                raise ValueError(
                    "hnsw.ef_search must be >= k (FAISS returns missing ids otherwise)"
                )
            self._approx = HnswSearch(
                params=HnswParams(m=self.hnsw.m, ef_construction=self.hnsw.ef_construction),
                ef_search=self.hnsw.ef_search,
            )
        if self.ivf is not None:
            if self.ivf.nprobe > self.ivf.nlist:
                raise ValueError("ivf.nprobe must not exceed ivf.nlist")
            if self.ivf.nlist * MIN_POINTS_PER_CELL > self.dataset.n_points:
                raise ValueError(
                    f"ivf.nlist must leave at least {MIN_POINTS_PER_CELL} points per cell "
                    "(FAISS k-means asks for that many training points)"
                )
            self._approx = IvfSearch(params=IvfParams(nlist=self.ivf.nlist), nprobe=self.ivf.nprobe)
        return self

    def approx(self) -> HnswSearch | IvfSearch:
        """The approximate index to compare with exact search, built by the validator."""
        return self._approx


class NeighborsOut(BaseModel):
    ids: list[int]
    distances: list[float] = Field(description="Euclidean distances, nearest first.")


class IvfCellsOut(BaseModel):
    centroids: list[list[float]] = Field(
        description="Cell centers, by cell id, with one coordinate per dimension."
    )
    cell_of_point: list[int] = Field(description="The cell that holds each point.")
    searched_cells: list[int] = Field(
        description="The nprobe cells the search scanned, nearest first."
    )
    points_compared: int = Field(
        description="Distances computed: every cell center plus every point in the scanned cells."
    )


class TimingOut(BaseModel):
    median: float
    min: float
    max: float

    @classmethod
    def of(cls, summary: Summary) -> "TimingOut":
        return cls(median=summary.median, min=summary.min, max=summary.max)


class SearchTimingOut(BaseModel):
    exact: TimingOut
    approx: TimingOut
    repeats: int


class SearchResponse(BaseModel):
    metric: Literal[Metric.L2]
    k: int
    query: list[float]
    approx_index: Literal["hnsw", "ivf"]
    exact: NeighborsOut
    approx: NeighborsOut = Field(
        description="Only filled slots: IVF returns fewer than k when its scanned cells do."
    )
    matched_ids: list[int]
    missed_ids: list[int] = Field(
        description="True neighbors that the approximate search did not return."
    )
    incorrect_ids: list[int] = Field(description="Approximate results that are not true neighbors.")
    recall: float = Field(description="Matched / k; an empty slot counts as a miss.")
    empty_slots: int = Field(
        description="Result slots IVF could not fill: its scanned cells held fewer than k points."
    )
    ivf: IvfCellsOut | None = Field(description="The IVF cells; null for HNSW.")
    timing_us: SearchTimingOut = Field(
        description="One query on the server, repeated; not a benchmark result."
    )


class PointsResponse(BaseModel):
    points: list[list[float]] = Field(description="One coordinate per dimension per point.")
    cluster_ids: list[int]


class LimitOut(BaseModel):
    min: float
    max: float


class PlaygroundDefaults(BaseModel):
    """The starting value of every playground parameter."""

    model_config = ConfigDict(extra="forbid")

    dim: int
    seed: int
    n_points: int
    n_clusters: int
    spread: float
    k: int
    m: int
    ef_construction: int
    ef_search: int
    nlist: int
    nprobe: int


class PlaygroundLimits(BaseModel):
    """The accepted range of every bounded playground parameter."""

    model_config = ConfigDict(extra="forbid")

    n_points: LimitOut
    n_clusters: LimitOut
    spread: LimitOut
    k: LimitOut
    m: LimitOut
    ef_construction: LimitOut
    ef_search: LimitOut
    nlist: LimitOut
    nprobe: LimitOut


class ConfigResponse(BaseModel):
    defaults: PlaygroundDefaults
    limits: PlaygroundLimits
    metric: Literal[Metric.L2]
    timing_repeats: int
    min_points_per_cell: int = Field(
        description="IVF needs nlist x this <= n_points (FAISS k-means training points)."
    )
    dimensions: list[int] = Field(description="The values dataset.dim accepts.")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    faiss_version: str
    numpy_version: str
    omp_threads: int = Field(
        description="OpenMP threads that every playground request sets for FAISS."
    )


class ErrorResponse(BaseModel):
    detail: str


class BenchmarkSummaryOut(BaseModel):
    name: str = Field(description="The published preset; GET /api/benchmarks/{name} serves it.")
    status: Literal["ok", "missing", "invalid"] = Field(
        description="missing: no result file yet (the detail route answers 404); invalid: the "
        "file cannot be served (the detail route answers 500)."
    )
    dataset: str | None = Field(description="What the run used; null unless status is ok.")


def _read(results_dir: Path, publication: Publication) -> BenchmarkResult:
    """Load a published result and log why it is invalid. Raises FileNotFoundError or
    InvalidResultError."""
    try:
        return load_published(results_dir, publication)
    except InvalidResultError as error:
        logger.error("invalid benchmark result file for %s: %s", publication.preset, error)
        raise


def _results_dir(request: Request) -> Path:
    results_dir: Path = request.app.state.results_dir
    return results_dir


ResultsDir = Annotated[Path, Depends(_results_dir)]

router = APIRouter()


async def _validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    # Same shape as FastAPI's default 422, without echoing the input: a NaN or infinite
    # input cannot be written back as JSON and would turn the 422 into a 500.
    details = [{k: v for k, v in e.items() if k != "input"} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(details)})


@router.get("/api/health")
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        faiss_version=faiss.__version__,
        numpy_version=np.__version__,
        omp_threads=REQUEST_FAISS_THREADS,
    )


@router.get("/api/playground/config")
def config() -> ConfigResponse:
    return ConfigResponse(
        defaults=PlaygroundDefaults.model_validate(DEFAULTS),
        limits=PlaygroundLimits.model_validate(
            {name: LimitOut(min=b.min, max=b.max) for name, b in LIMITS.items()}
        ),
        metric=Metric.L2,
        timing_repeats=TIMING_REPEATS,
        min_points_per_cell=MIN_POINTS_PER_CELL,
        dimensions=list(DIMENSIONS),
    )


@router.get("/api/playground/points")
def points(params: Annotated[DatasetParams, Query()]) -> PointsResponse:
    data = playground.generate(params.dataset())
    return PointsResponse(
        points=[[float(v) for v in point] for point in data.base],
        cluster_ids=data.base_clusters.tolist(),
    )


@router.post("/api/playground/search")
def search(request: SearchRequest) -> SearchResponse:
    _use_request_faiss_threads()
    approx = request.approx()
    result = playground.compare(
        request.dataset.dataset(), request.query, k=request.k, approx=approx
    )
    cells = result.cells
    return SearchResponse(
        metric=Metric.L2,
        k=request.k,
        query=request.query,
        approx_index="ivf" if isinstance(approx, IvfSearch) else "hnsw",
        exact=NeighborsOut(ids=result.exact.ids, distances=result.exact.distances),
        approx=NeighborsOut(ids=result.approx.ids, distances=result.approx.distances),
        matched_ids=result.matched_ids,
        missed_ids=result.missed_ids,
        incorrect_ids=result.incorrect_ids,
        recall=result.recall,
        empty_slots=result.empty_slots,
        ivf=None
        if cells is None
        else IvfCellsOut(
            centroids=[list(c) for c in cells.centroids],
            cell_of_point=cells.cell_of_point,
            searched_cells=cells.searched_cells,
            points_compared=cells.points_compared,
        ),
        timing_us=SearchTimingOut(
            exact=TimingOut.of(result.exact_us),
            approx=TimingOut.of(result.approx_us),
            repeats=result.repeats,
        ),
    )


@router.get("/api/benchmarks")
def benchmarks(results_dir: ResultsDir) -> list[BenchmarkSummaryOut]:
    summaries: list[BenchmarkSummaryOut] = []
    for publication in PUBLICATIONS:
        try:
            result = _read(results_dir, publication)
        except FileNotFoundError:
            summaries.append(
                BenchmarkSummaryOut(name=publication.preset, status="missing", dataset=None)
            )
        except InvalidResultError:
            summaries.append(
                BenchmarkSummaryOut(name=publication.preset, status="invalid", dataset=None)
            )
        else:
            summaries.append(
                BenchmarkSummaryOut(
                    name=publication.preset, status="ok", dataset=result.dataset.description
                )
            )
    return summaries


@router.get(
    "/api/benchmarks/{name}",
    responses={
        404: {"model": ErrorResponse, "description": "Not a published name, or no result yet."},
        500: {"model": ErrorResponse, "description": "The result file is invalid or outdated."},
    },
)
def benchmark(name: str, results_dir: ResultsDir) -> BenchmarkResult:
    publication = next((p for p in PUBLICATIONS if p.preset == name), None)
    if publication is None:
        raise HTTPException(404, "No published benchmark has this name.")
    try:
        return _read(results_dir, publication)
    except FileNotFoundError as error:
        raise HTTPException(404, f"No benchmark result yet. {RERUN_HINT}") from error
    except InvalidResultError as error:
        raise HTTPException(
            500, f"The benchmark result file is invalid or outdated. {RERUN_HINT}"
        ) from error


def create_app(*, results_dir: Path, web_dir: Path | None = None) -> FastAPI:
    """Build the API. Every request that runs FAISS uses ``REQUEST_FAISS_THREADS`` OpenMP threads.

    Only the published results (``vecbench.results.PUBLICATIONS``) in ``results_dir`` are
    served; a request names one by its preset and never names a file.

    When ``web_dir`` holds a built frontend (``index.html``), it is served at ``/`` after the
    API routes, so ``/api/...`` always reaches the API.
    """
    app = FastAPI(
        title="vecbench",
        version="0.1.0",
        description=(
            "Exact versus approximate vector search (HNSW and IVF): a 2-D and 3-D playground "
            "and benchmark results."
        ),
        exception_handlers={RequestValidationError: _validation_error},
    )
    app.state.results_dir = results_dir
    app.include_router(router)
    if web_dir is not None and (web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
