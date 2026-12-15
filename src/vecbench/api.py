"""HTTP API for the 2-D playground and the published benchmark result.

Handlers are plain ``def`` functions, so FastAPI runs the CPU-bound FAISS work in its thread
pool instead of on the event loop. Each playground request builds its own indexes from a seed;
no index is shared between requests, so concurrent requests cannot affect each other.
There is no authentication: this is a local, single-user demo, served on 127.0.0.1 by default.
"""

import json
import logging
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vecbench import playground
from vecbench.bench import BenchmarkResult, load_result
from vecbench.playground import (
    DEFAULTS,
    LIMITS,
    MIN_POINTS_PER_CELL,
    TIMING_REPEATS,
    HnswSearch,
    IvfSearch,
    PlaygroundDataset,
)
from vecbench.search import HnswParams, IvfParams

logger = logging.getLogger(__name__)

RERUN_HINT = "Run `uv run vecbench bench --preset full --report` to create it."


def _use_one_faiss_thread() -> int:
    """Limit FAISS to one OpenMP thread in the current thread and return the setting.

    OpenMP thread settings are per thread, and FastAPI runs each request in a worker thread,
    so a setting made at startup would not reach the requests. One thread keeps HNSW builds
    reproducible and stops concurrent requests from competing for every core.
    """
    faiss.omp_set_num_threads(1)
    return faiss.omp_get_max_threads()


def _bounded(name: str) -> Any:
    return Field(ge=LIMITS[name].min, le=LIMITS[name].max)


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class DatasetParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0, le=2**32 - 1)
    n_points: int = _bounded("n_points")
    n_clusters: int = _bounded("n_clusters")
    spread: float = Field(ge=LIMITS["spread"].min, le=LIMITS["spread"].max, allow_inf_nan=False)


class HnswSearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    m: int = _bounded("m")
    ef_construction: int = _bounded("ef_construction")
    ef_search: int = _bounded("ef_search")


class IvfSearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nlist: int = _bounded("nlist")
    nprobe: int = _bounded("nprobe")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetParams
    query: tuple[FiniteFloat, FiniteFloat]
    k: int = _bounded("k")
    hnsw: HnswSearchParams | None = None
    ivf: IvfSearchParams | None = None

    @model_validator(mode="after")
    def _one_valid_index(self) -> Self:
        if (self.hnsw is None) == (self.ivf is None):
            raise ValueError("set exactly one of hnsw and ivf")
        if self.hnsw is not None and self.hnsw.ef_search < self.k:
            raise ValueError("hnsw.ef_search must be >= k (FAISS returns missing ids otherwise)")
        if self.ivf is not None:
            if self.ivf.nprobe > self.ivf.nlist:
                raise ValueError("ivf.nprobe must not exceed ivf.nlist")
            if self.ivf.nlist * MIN_POINTS_PER_CELL > self.dataset.n_points:
                raise ValueError(
                    f"ivf.nlist must leave at least {MIN_POINTS_PER_CELL} points per cell "
                    "(FAISS k-means asks for that many training points)"
                )
        return self

    def approx(self) -> HnswSearch | IvfSearch:
        """The approximate index to compare with exact search."""
        if self.ivf is not None:
            return IvfSearch(params=IvfParams(nlist=self.ivf.nlist), nprobe=self.ivf.nprobe)
        if self.hnsw is not None:
            return HnswSearch(
                params=HnswParams(m=self.hnsw.m, ef_construction=self.hnsw.ef_construction),
                ef_search=self.hnsw.ef_search,
            )
        raise ValueError("set exactly one of hnsw and ivf")  # the validator rules this out


class NeighborsOut(BaseModel):
    ids: list[int]
    distances: list[float] = Field(description="Euclidean distances, nearest first.")


class IvfCellsOut(BaseModel):
    centroids: list[tuple[float, float]] = Field(description="Cell centers, by cell id.")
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


class SearchTiming(BaseModel):
    exact: TimingOut
    approx: TimingOut
    repeats: int


class SearchResponse(BaseModel):
    metric: Literal["l2"]
    k: int
    query: tuple[float, float]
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
    timing_us: SearchTiming = Field(
        description="One query on the server, repeated; not a benchmark result."
    )


class PointsResponse(BaseModel):
    points: list[tuple[float, float]]
    cluster_ids: list[int]


class LimitOut(BaseModel):
    min: float
    max: float


class ConfigResponse(BaseModel):
    defaults: dict[str, float]
    limits: dict[str, LimitOut]
    metric: Literal["l2"]
    timing_repeats: int
    min_points_per_cell: int = Field(
        description="IVF needs nlist x this <= n_points (FAISS k-means training points)."
    )


class HealthResponse(BaseModel):
    status: Literal["ok"]
    faiss_version: str
    numpy_version: str
    omp_threads: int


def create_app(*, results_path: Path, web_dir: Path | None = None) -> FastAPI:
    """Build the API. Every request that runs FAISS uses one OpenMP thread.

    When ``web_dir`` holds a built frontend (``index.html``), it is served at ``/`` after the
    API routes, so ``/api/...`` always reaches the API.
    """
    app = FastAPI(
        title="vecbench",
        version="0.1.0",
        description=(
            "Exact versus approximate vector search (HNSW and IVF): a 2-D playground and "
            "benchmark results."
        ),
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        # Same shape as FastAPI's default 422, without echoing the input: a NaN or infinite
        # input cannot be written back as JSON and would turn the 422 into a 500.
        details = [{k: v for k, v in e.items() if k != "input"} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(details)})

    @app.get("/api/health")
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            faiss_version=faiss.__version__,
            numpy_version=np.__version__,
            omp_threads=_use_one_faiss_thread(),
        )

    @app.get("/api/playground/config")
    def config() -> ConfigResponse:
        return ConfigResponse(
            defaults=DEFAULTS,
            limits={name: LimitOut(min=b.min, max=b.max) for name, b in LIMITS.items()},
            metric="l2",
            timing_repeats=TIMING_REPEATS,
            min_points_per_cell=MIN_POINTS_PER_CELL,
        )

    @app.get("/api/playground/points")
    def points(params: Annotated[DatasetParams, Query()]) -> PointsResponse:
        data = playground.generate(PlaygroundDataset(**params.model_dump()))
        return PointsResponse(
            points=[(float(x), float(y)) for x, y in data.base],
            cluster_ids=data.base_clusters.tolist(),
        )

    @app.post("/api/playground/search")
    def search(request: SearchRequest) -> SearchResponse:
        _use_one_faiss_thread()
        approx = request.approx()
        result = playground.compare(
            PlaygroundDataset(**request.dataset.model_dump()),
            request.query,
            k=request.k,
            approx=approx,
        )
        return SearchResponse(
            metric="l2",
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
            ivf=None if result.cells is None else IvfCellsOut(**vars(result.cells)),
            timing_us=SearchTiming(
                exact=TimingOut(**vars(result.exact_us)),
                approx=TimingOut(**vars(result.approx_us)),
                repeats=result.repeats,
            ),
        )

    @app.get("/api/benchmark")
    def benchmark() -> BenchmarkResult:
        try:
            return load_result(results_path)
        except FileNotFoundError as error:
            raise HTTPException(404, f"No benchmark result yet. {RERUN_HINT}") from error
        except (ValidationError, json.JSONDecodeError) as error:
            logger.error("invalid benchmark result file: %s", error)
            raise HTTPException(
                500, f"The benchmark result file is invalid or outdated. {RERUN_HINT}"
            ) from error

    if web_dir is not None and (web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
