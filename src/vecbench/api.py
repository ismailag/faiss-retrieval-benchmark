"""HTTP API for the 2-D and 3-D playground and the published benchmark results.

Handlers are plain ``def`` functions, so FastAPI runs the CPU-bound FAISS work in its thread
pool instead of on the event loop. A search on synthetic points builds its own indexes from a
seed. A search on a stored dataset in the data folder (``vecbench data import``) uses the indexes
that ``vecbench.retrieval`` keeps in memory; they do not change after they are built, so
concurrent requests can share them. The routes in this module only read. Those that change the
data folder are in ``vecbench.data_api``, with their own rules on who may use them. The live
search and the relevance of chunks follow these rules too, because they ask the user's own
database and a provider that the user pays.
There is no authentication: this is a local, single-user tool, served on 127.0.0.1 by default.

Model names: a whole response body ends in ``Response``, an object inside a body (a list
item or a nested field) ends in ``Out``, and request bodies and parameters have neither.
"""

import base64
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import faiss
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from vecbench import data_api, live, playground, relevance
from vecbench.advice import DEFAULT_TARGET_RECALL, Advice, advice_path, advise
from vecbench.embed import EmbeddingError
from vecbench.jobs import JobRunner
from vecbench.metrics import Summary
from vecbench.playground import (
    DEFAULTS,
    DIMENSIONS,
    LIMITS,
    STORED_DEFAULTS,
    STORED_LIMITS,
    TIMING_REPEATS,
    Bounds,
    Comparison,
    HnswSearch,
    IvfSearch,
    PlaygroundDataset,
    PlaygroundDefaults,
    PlaygroundLimits,
    StoredPlayground,
)
from vecbench.question_model import BUILT_IN, Question, find_question_model
from vecbench.results import (
    PUBLICATIONS,
    ApproxKind,
    BenchmarkResult,
    InvalidResultError,
    Publication,
    load_published,
    load_result,
)
from vecbench.retrieval import searched_count
from vecbench.search import MIN_POINTS_PER_CELL, HnswParams, IvfParams, Metric
from vecbench.sources import SourceError
from vecbench.store import (
    MANIFEST_FILE,
    NAME_PATTERN,
    Passage,
    SourceHnsw,
    StoredDatasetError,
    read_manifest,
    read_passages,
    source_vector_count,
)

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


def _bounded(bounds: Bounds) -> Any:
    return Field(ge=bounds.min, le=bounds.max)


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
    n_points: int = _bounded(LIMITS.n_points)
    n_clusters: int = _bounded(LIMITS.n_clusters)
    spread: float = Field(ge=LIMITS.spread.min, le=LIMITS.spread.max, allow_inf_nan=False)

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

    m: int = _bounded(LIMITS.m)
    ef_construction: int = _bounded(LIMITS.ef_construction)
    ef_search: int = _bounded(LIMITS.ef_search)


class IvfSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nlist: int = _bounded(LIMITS.nlist)
    nprobe: int = _bounded(LIMITS.nprobe)


class StoredHnswSettings(HnswSettings):
    m: int = _bounded(STORED_LIMITS.m)
    ef_construction: int = _bounded(STORED_LIMITS.ef_construction)
    ef_search: int = _bounded(STORED_LIMITS.ef_search)


class StoredIvfSettings(IvfSettings):
    nlist: int = _bounded(STORED_LIMITS.nlist)
    nprobe: int = _bounded(STORED_LIMITS.nprobe)


def _approx_search(
    k: int, hnsw: HnswSettings | None, ivf: IvfSettings | None, n_points: int | None
) -> HnswSearch | IvfSearch:
    """The approximate index of a search request, after the rules FAISS needs.

    ``n_points`` is None for a stored dataset, whose size the request does not hold: the search
    checks the points per cell itself.
    """
    if hnsw is not None and ivf is None:
        if hnsw.ef_search < k:
            raise ValueError("hnsw.ef_search must be >= k (FAISS returns missing ids otherwise)")
        return HnswSearch(
            params=HnswParams(m=hnsw.m, ef_construction=hnsw.ef_construction),
            ef_search=hnsw.ef_search,
        )
    if ivf is not None and hnsw is None:
        if ivf.nprobe > ivf.nlist:
            raise ValueError("ivf.nprobe must not exceed ivf.nlist")
        if n_points is not None and ivf.nlist * MIN_POINTS_PER_CELL > n_points:
            raise ValueError(
                f"ivf.nlist must leave at least {MIN_POINTS_PER_CELL} points per cell "
                "(FAISS k-means asks for that many training points)"
            )
        return IvfSearch(params=IvfParams(nlist=ivf.nlist), nprobe=ivf.nprobe)
    raise ValueError("set exactly one of hnsw and ivf")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetParams
    query: list[FiniteFloat] = Field(
        min_length=min(DIMENSIONS),
        max_length=max(DIMENSIONS),
        description="One coordinate per dimension of the dataset.",
    )
    k: int = _bounded(LIMITS.k)
    hnsw: HnswSettings | None = None
    ivf: IvfSettings | None = None

    _approx: HnswSearch | IvfSearch = PrivateAttr()

    @model_validator(mode="after")
    def _one_valid_index(self) -> Self:
        if len(self.query) != self.dataset.dim:
            raise ValueError(f"query must have {self.dataset.dim} coordinates (dataset.dim)")
        self._approx = _approx_search(self.k, self.hnsw, self.ivf, self.dataset.n_points)
        return self

    def approx(self) -> HnswSearch | IvfSearch:
        """The approximate index to compare with exact search, built by the validator."""
        return self._approx


class StoredViewParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dim: int = Field(
        default=2,
        ge=min(DIMENSIONS),
        le=max(DIMENSIONS),
        description="Dimensions of the t-SNE map; the search uses every dimension of the vectors.",
    )
    seed: int = Field(ge=0, le=2**32 - 1, description="Seed of the drawn sample and of the map.")
    n_points: int = Field(
        ge=STORED_LIMITS.n_points.min,
        le=STORED_LIMITS.n_points.max,
        description="Vectors to draw on the map; capped at the dataset's size. The search does "
        "not depend on it.",
    )


class NeighborhoodParams(StoredViewParams):
    row: int = Field(ge=0, description="The sampled vector: an index into the map's points.")


MAX_QUESTION_CHARS = 1_000
MAX_HNSW_EF = 10_000
"""Of a live search. The source has its own limit and names it."""


class StoredStart(BaseModel):
    """What a search of a stored dataset starts from: a spot on its map, or a question."""

    model_config = ConfigDict(extra="forbid")

    dataset: StoredViewParams | None = Field(
        default=None,
        description="The map that a spot is on, and that shows the results. A question needs none: "
        "without it the answer comes sooner, and says nothing about places on a map.",
    )
    query: list[FiniteFloat] | None = Field(
        default=None,
        min_length=min(DIMENSIONS),
        max_length=max(DIMENSIONS),
        description="The clicked spot: one coordinate per dimension of the map. The server "
        "builds the query's full vector from the sampled vectors drawn nearest to it. Give "
        "either query or question.",
    )
    question: str | None = Field(
        default=None,
        max_length=MAX_QUESTION_CHARS,
        description="A question or any other text, for a dataset with a question_model. That "
        "model embeds it: on the server, or at the web address that the user checked.",
    )

    _start: list[float] | str = PrivateAttr()

    @model_validator(mode="after")
    def _keep_the_start(self) -> Self:
        self._start = self._one_start()
        return self

    def _one_start(self) -> list[float] | str:
        if self.query is not None and self.question is None:
            dim = self.map().dim
            if len(self.query) != dim:
                raise ValueError(f"query must have {dim} coordinates (dataset.dim)")
            return self.query
        if self.question is not None and self.query is None:
            if not self.question.strip():
                raise ValueError("question must not be blank")
            return self.question.strip()
        raise ValueError("give either query or question")

    def start(self) -> list[float] | str:
        """What to search from: the spot, or the question's text."""
        return self._start

    def map(self) -> StoredViewParams:
        """The map of a spot, which always has one."""
        if self.dataset is None:
            raise ValueError("a spot needs the map that it is on (dataset)")
        return self.dataset


class StoredSearchRequest(StoredStart):
    k: int = _bounded(STORED_LIMITS.k)
    hnsw: StoredHnswSettings | None = None
    ivf: StoredIvfSettings | None = None

    _approx: HnswSearch | IvfSearch = PrivateAttr()

    @model_validator(mode="after")
    def _one_index(self) -> Self:
        self._approx = _approx_search(self.k, self.hnsw, self.ivf, None)
        return self

    def approx(self) -> HnswSearch | IvfSearch:
        """The approximate index to compare with exact search, built by the validator."""
        return self._approx


class LiveSearchRequest(StoredStart):
    k: int = _bounded(STORED_LIMITS.k)
    hnsw_ef: int | None = Field(
        default=None,
        ge=1,
        le=MAX_HNSW_EF,
        description="The hnsw_ef that the user's app sends with a search; null when it sends "
        "none, and then the source uses its own.",
    )


MAX_RATED_ROWS = 2 * int(STORED_LIMITS.k.max)
"""Both lists of the largest search, with no chunk in common."""


class RelevanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=MAX_QUESTION_CHARS, description="The user's question.")
    rows: list[Annotated[int, Field(ge=0)]] = Field(
        min_length=1,
        max_length=MAX_RATED_ROWS,
        description="The chunks to rate: the ids of both result lists of a search. One that comes "
        "twice counts once.",
    )

    @field_validator("question")
    @classmethod
    def _has_words(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("question must not be blank")
        return question.strip()


class NeighborsOut(BaseModel):
    ids: list[int] = Field(
        description="Point indexes for synthetic data; dataset rows for a stored dataset."
    )
    scores: list[float] = Field(
        description="Nearest first: Euclidean distances (metric l2) or cosine similarities "
        "(metric cosine)."
    )


class IvfCellsOut(BaseModel):
    centroids: list[list[float]] = Field(
        description="Cell centers, by cell id, with one coordinate per dimension of the view "
        "(map coordinates for a stored dataset)."
    )
    cell_of_point: list[int] = Field(description="The cell that holds each drawn point.")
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
    def of(cls, summary: Summary) -> Self:
        return cls(median=summary.median, min=summary.min, max=summary.max)


class SearchTimingOut(BaseModel):
    exact: TimingOut
    approx: TimingOut
    repeats: int


class PassageOut(BaseModel):
    id: int | str = Field(description="The vector's id in the source it was imported from.")
    text: str | None = Field(description="Its whole text; null if the source had none for it.")


class ResultPassageOut(PassageOut):
    row: int = Field(description="The dataset row: an id of the exact or the approx list.")


class ResultPositionOut(BaseModel):
    row: int = Field(description="The dataset row: an id of the exact or the approx list.")
    point: list[float] = Field(
        description="Its dot on the map, or about where the map puts it when it is not drawn."
    )


class SearchResponse(BaseModel):
    metric: Metric = Field(
        description="l2 for synthetic data; cosine, in the vectors' full dimension, for a "
        "stored dataset."
    )
    k: int
    query: list[float] = Field(
        description="The query on the view: itself for synthetic data; for a stored dataset the "
        "clicked spot on the map, or about where the map puts the question. Empty without a map."
    )
    approx_index: ApproxKind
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
    n_searched: int = Field(
        description="The vectors that both searches ran on. A stored dataset is searched whole, "
        "up to a limit; above it, in a seeded sample."
    )
    positions: list[ResultPositionOut] | None = Field(
        description="Stored dataset only: where the map puts every vector in either result list; "
        "null without a map."
    )
    map_recall: float | None = Field(
        description="Stored dataset only: the share of the k exact neighbors that are among the "
        "k dots drawn nearest the query on the map, a measure of the map, not of the search. "
        "Null without a map, when the map does not draw every searched vector, and for synthetic "
        "data, whose points are their own view."
    )
    empty_slots: int = Field(
        description="Result slots IVF could not fill: its scanned cells held fewer than k points."
    )
    ivf: IvfCellsOut | None = Field(description="The IVF cells; null for HNSW.")
    embed_ms: float | None = Field(
        description="A question only: the milliseconds the model took to turn it into its "
        "vector, measured once and with the network for a model at a web address; not a "
        "benchmark result."
    )
    passages: list[ResultPassageOut] | None = Field(
        description="The text of every vector in either result list, by row; null when the "
        "dataset has no text."
    )
    timing_us: SearchTimingOut = Field(
        description="One query on the server, repeated; not a benchmark result."
    )


class LiveTextOut(BaseModel):
    rank: int = Field(description="Its place in the answer that it comes from, from 1.")
    score: float = Field(description="The source's own score: higher is nearer.")
    text: str | None = Field(description="Its text in the source now; null if it has none.")
    lost: bool = Field(description="A right text that the source's own search did not find.")


class LiveSearchResponse(BaseModel):
    k: int
    exact: list[LiveTextOut] = Field(
        description="The right texts, best first, by the source's own exact search. Fewer than k "
        "when the source holds fewer."
    )
    instead: list[LiveTextOut] = Field(
        description="What the source's normal search gave in the places of the lost texts. A text "
        "with the same score as a right one counts as right."
    )
    n_points: int | None = Field(description="Vectors in the source now, by its own count.")
    n_indexed: int | None = Field(
        description="How many of them are in the source's HNSW index, by its own count. 0: it has "
        "none and compares every vector."
    )


class RatedChunkOut(BaseModel):
    row: int
    relevance: float | None = Field(
        description="How relevant the text is to the question, from 0 to 1, as the model predicts "
        "it: not the truth. Null for a chunk without text, which is not sent."
    )


class RelevanceResponse(BaseModel):
    chunks: list[RatedChunkOut]
    n_sent: int = Field(
        description="Texts that were sent to the provider for this answer. The others were rated "
        "for the same question before, or are equal to one of these."
    )


class PointsResponse(BaseModel):
    points: list[list[float]] = Field(description="One coordinate per dimension per point.")
    cluster_ids: list[int]


class QuestionModelOut(BaseModel):
    name: str
    host: str | None = Field(
        description="Where every question is sent; null when it stays on the server's computer."
    )


class LiveSourceOut(BaseModel):
    host: str = Field(description="The user's own database, which a live search asks.")
    problem: str | None = Field(description="Why this copy has no live search; null if it has.")


class StoredDatasetOut(BaseModel):
    name: str
    dim: int = Field(description="Dimension of the vectors.")
    n_base: int
    n_queries: int
    n_vectors: int = Field(
        description="The source's vectors: the base, and the queries that the import held out "
        "of them."
    )
    n_searched: int = Field(
        description="The vectors that a search reads: all n_vectors, or a seeded sample above "
        "the search limit."
    )
    public: bool = Field(description="A public dataset, not the user's own data.")
    source_hnsw: SourceHnsw | None = Field(
        description="The build settings of the HNSW index that the source searches with, when it "
        "tells them (Qdrant)."
    )
    has_text: bool = Field(description="The text behind its vectors was stored with them.")
    question_model: QuestionModelOut | None = Field(
        description="The model that embeds typed questions to it; null when no model is known to "
        "have made its vectors, so it takes no questions."
    )
    live: LiveSourceOut | None = Field(
        description="The database behind this copy; null when it is not a copy of a database that "
        "a live search can ask, or when the server listens on a network."
    )


class MapQualityOut(BaseModel):
    k: int
    recall: float = Field(
        description="Neighbourhood recall@k: the share of a vector's k nearest neighbors (cosine, "
        "full dimension) that are also among its k nearest dots (Euclidean, on the map)."
    )
    trustworthiness: float = Field(
        description="1 when no dot among a vector's k nearest on the map is far from it in full "
        "dimension; lower as such dots rank farther (Venna and Kaski)."
    )
    continuity: float = Field(
        description="1 when none of a vector's k nearest neighbors is drawn far from it; lower "
        "as they are drawn farther."
    )


class StoredPointsResponse(BaseModel):
    metric: Literal[Metric.COSINE]
    points: list[list[float]] = Field(
        description="The drawn sample of the vectors on the t-SNE map."
    )
    rows: list[int] = Field(
        description="The dataset row of each point, ascending: the id it has in a search result."
    )
    quality: list[MapQualityOut] = Field(
        description="How much of each vector's neighborhood the map keeps, at k 5, 10, 20 and 50 "
        "(k at or above half the sample is left out), over the first quality_queries sampled "
        "vectors, each left out of its own neighbors: how far nearness on the map can be trusted."
    )
    quality_queries: int = Field(description="Sampled vectors the quality is measured over.")
    dataset_dim: int = Field(description="Dimension of the vectors, in which the search runs.")
    n_searched: int = Field(description="The vectors that a search on this dataset reads.")
    n_stored: int = Field(
        description="The source's vectors in the dataset; more than n_searched when the dataset "
        "is above the search limit."
    )


EXCERPT_CHARS = 160
"""The start of a neighbor's text that the neighborhood response holds."""
SMOOTHING_DOTS = 15
"""Nearest dots sent per dot, over which the web app can smooth the colors of the map."""


class PreservationResponse(BaseModel):
    n_points: int
    k_max: int = Field(
        description="The largest k measured: 200, or less than half of a smaller sample."
    )
    mean_recall: list[float] = Field(
        description="Neighbourhood recall@k averaged over every sampled vector, for k from 1 to "
        "k_max. The quality of the points response is the same measure over its first "
        "quality_queries vectors."
    )
    kept: str = Field(
        description="Base64 of n_points x k_max unsigned bytes, one row per vector: byte k - 1 is "
        "how many of the vector's k nearest neighbors (cosine, full dimension) are also among its "
        "k nearest dots (Euclidean, on the map). Divided by k, it is the vector's recall@k."
    )
    smoothing_dots: int
    nearest_dots: str = Field(
        description="Base64 of n_points x smoothing_dots little-endian unsigned 16-bit ids, one "
        "row per dot: the dots nearest to it on the map, nearest first, without itself."
    )


class RankedNeighborsOut(BaseModel):
    ids: list[int]
    other_ranks: list[int] = Field(
        description="Each id's rank in the other space among all other sampled vectors, nearest "
        "first from 1."
    )
    similarities: list[float] = Field(description="Cosine similarity, in full dimension.")
    excerpts: list[str | None] | None = Field(
        description="The start of the text behind each id, on one line; null for a vector "
        "without text. The list is null when the import kept no text."
    )


class NeighborhoodResponse(BaseModel):
    row: int
    k_max: int
    passage: PassageOut | None = Field(
        description="The text behind the vector; null when the import kept no text."
    )
    vectors: RankedNeighborsOut = Field(
        description="The vector's k_max nearest neighbors (cosine, full dimension), nearest "
        "first; other_ranks are their ranks on the map. At k, an id among the first k is preserved "
        "if its other rank is at most k, and displaced otherwise."
    )
    dots: RankedNeighborsOut = Field(
        description="Its k_max nearest dots (Euclidean, on the map), nearest first; other_ranks "
        "are their ranks among the vectors. At k, an id among the first k is a false neighbor if "
        "its other rank is above k."
    )


class ConfigResponse(BaseModel):
    defaults: PlaygroundDefaults = Field(description="For synthetic data: a weak graph.")
    limits: PlaygroundLimits
    stored_defaults: PlaygroundDefaults = Field(description="For a stored dataset: normal values.")
    stored_limits: PlaygroundLimits
    metric: Literal[Metric.L2]
    timing_repeats: int
    min_points_per_cell: int = Field(
        description="IVF needs nlist x this <= the searched vectors (FAISS k-means training "
        "points)."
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


def _data_dir(request: Request) -> Path:
    data_dir: Path = request.app.state.data_dir
    return data_dir


DataDir = Annotated[Path, Depends(_data_dir)]
DatasetName = Annotated[
    str, PathParam(pattern=f"^{NAME_PATTERN.pattern}$", description="A stored dataset's name.")
]
STORED_ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "No stored dataset has this name."},
    500: {"model": ErrorResponse, "description": "The dataset's files changed after the import."},
}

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
        defaults=DEFAULTS,
        limits=LIMITS,
        stored_defaults=STORED_DEFAULTS,
        stored_limits=STORED_LIMITS,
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
    try:
        result = playground.compare(
            request.dataset.dataset(), request.query, k=request.k, approx=request.approx()
        )
    except ValueError as error:
        # The request model checks these rules first, with field-level messages; a rule it
        # misses still reaches the client as an invalid request, not as a server error.
        raise HTTPException(422, str(error)) from error
    return _search_response(result, k=request.k, approx=request.approx())


@router.get("/api/playground/datasets")
def datasets(request: Request, data_dir: DataDir) -> list[StoredDatasetOut]:
    """Stored datasets, by name. Their origin is private: only this computer learns its host."""
    found: list[StoredDatasetOut] = []
    if not data_dir.is_dir():
        return found
    for folder in sorted(data_dir.iterdir()):
        if not (NAME_PATTERN.fullmatch(folder.name) and (folder / MANIFEST_FILE).is_file()):
            continue
        try:
            manifest = read_manifest(data_dir, folder.name)
        except StoredDatasetError as error:
            logger.error("skipping stored dataset %s: %s", folder.name, error)
            continue
        model = find_question_model(data_dir, manifest)
        if model is not None and model.url is not None and not request.app.state.local:
            model = None  # like _question: it takes none here, and its host is private
        host = live.live_host(manifest) if request.app.state.local else None
        found.append(
            StoredDatasetOut(
                name=manifest.name,
                dim=manifest.dim,
                n_base=manifest.n_base,
                n_queries=manifest.n_queries,
                n_vectors=source_vector_count(manifest),
                n_searched=searched_count(manifest),
                public=manifest.source.public,
                source_hnsw=manifest.source_hnsw,
                has_text=manifest.text is not None,
                question_model=None
                if model is None
                else QuestionModelOut(name=model.name, host=model.host),
                live=None
                if host is None
                else LiveSourceOut(host=host, problem=live.live_problem(manifest)),
            )
        )
    return found


def _stored(data_dir: Path, name: str, params: StoredViewParams) -> StoredPlayground:
    return StoredPlayground(
        root=data_dir, name=name, seed=params.seed, n_points=params.n_points, dim=params.dim
    )


def _stored_error(error: Exception) -> HTTPException:
    """404 for a missing dataset, 500 for changed files, 503 when questions cannot be embedded
    here, 422 for any other invalid input."""
    if isinstance(error, FileNotFoundError):
        return HTTPException(404, str(error))
    if isinstance(error, StoredDatasetError):
        logger.error("stored dataset cannot be used: %s", error)
        return HTTPException(500, str(error))
    if isinstance(error, EmbeddingError):
        return HTTPException(503, str(error))
    return HTTPException(422, str(error))


@router.get("/api/playground/stored/{name}/points", responses=STORED_ERRORS)
def stored_points(
    name: DatasetName, params: Annotated[StoredViewParams, Query()], data_dir: DataDir
) -> StoredPointsResponse:
    _use_request_faiss_threads()
    try:
        view = playground.stored_view(_stored(data_dir, name, params))
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    return StoredPointsResponse(
        metric=Metric.COSINE,
        points=view.points.tolist(),
        rows=view.rows.tolist(),
        quality=[
            MapQualityOut(
                k=q.k,
                recall=q.recall,
                trustworthiness=q.trustworthiness,
                continuity=q.continuity,
            )
            for q in view.quality.by_k
        ],
        quality_queries=view.quality.n_queries,
        dataset_dim=view.dataset_dim,
        n_searched=view.n_searched,
        n_stored=view.n_stored,
    )


@router.get("/api/playground/stored/{name}/preservation", responses=STORED_ERRORS)
def stored_preservation(
    name: DatasetName, params: Annotated[StoredViewParams, Query()], data_dir: DataDir
) -> PreservationResponse:
    _use_request_faiss_threads()
    try:
        result = playground.stored_preservation(_stored(data_dir, name, params))
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    dots = result.near_on_map[:, :SMOOTHING_DOTS]
    return PreservationResponse(
        n_points=len(result.kept),
        k_max=result.k_max,
        mean_recall=result.mean_recall().tolist(),
        kept=base64.b64encode(result.kept.tobytes()).decode("ascii"),
        smoothing_dots=dots.shape[1],
        nearest_dots=base64.b64encode(dots.astype("<u2").tobytes()).decode("ascii"),
    )


def _excerpts(ids: list[int], passages: dict[int, Passage] | None) -> list[str | None] | None:
    if passages is None:
        return None
    texts = (passages[i].text for i in ids)
    return [None if t is None else " ".join(t[:EXCERPT_CHARS].split()) for t in texts]


@router.get("/api/playground/stored/{name}/neighborhood", responses=STORED_ERRORS)
def stored_neighborhood(
    name: DatasetName, params: Annotated[NeighborhoodParams, Query()], data_dir: DataDir
) -> NeighborhoodResponse:
    _use_request_faiss_threads()
    try:
        found = playground.stored_neighbourhood(_stored(data_dir, name, params), params.row)
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    near, passages = found.near, found.passages
    space_ids, map_ids = near.space_ids.tolist(), near.map_ids.tolist()
    own = None if passages is None else passages[params.row]
    return NeighborhoodResponse(
        row=params.row,
        k_max=len(space_ids),
        passage=None if own is None else PassageOut(id=own.id, text=own.text),
        vectors=RankedNeighborsOut(
            ids=space_ids,
            other_ranks=near.space_map_ranks.tolist(),
            similarities=near.space_similarities.tolist(),
            excerpts=_excerpts(space_ids, passages),
        ),
        dots=RankedNeighborsOut(
            ids=map_ids,
            other_ranks=near.map_space_ranks.tolist(),
            similarities=near.map_similarities.tolist(),
            excerpts=_excerpts(map_ids, passages),
        ),
    )


def _question(http: Request, data_dir: Path, name: str, text: str) -> Question:
    """The question with its model. One for a web address may come only from the own page: it
    leaves this computer, with the user's key."""
    model = find_question_model(data_dir, read_manifest(data_dir, name))
    if model is None:
        raise ValueError(
            f"as far as this tool knows, the vectors of {name!r} are not from {BUILT_IN.name} or "
            "another model it can use, so a question cannot be compared with them: check a model "
            f"with `vecbench model check --dataset {name}`, or make new vectors with `vecbench "
            f"data embed --from {name}`"
        )
    if model.url is None:
        return Question(text, model)
    data_api.only_own_page(http)
    return Question(text, model, http.app.state.model_keys.get(model.url))


@router.post(
    "/api/playground/stored/{name}/search",
    responses={
        **STORED_ERRORS,
        503: {
            "model": ErrorResponse,
            "description": "The model for questions cannot be used: it is not installed on the "
            "server, or its web address gives no answer.",
        },
    },
)
def stored_search(
    name: DatasetName, request: StoredSearchRequest, data_dir: DataDir, http: Request
) -> SearchResponse:
    _use_request_faiss_threads()
    try:
        start = request.start()
        query = _question(http, data_dir, name, start) if isinstance(start, str) else start
        if isinstance(query, Question) and request.dataset is None:
            result = playground.answer_question(
                data_dir, name, query, k=request.k, approx=request.approx()
            )
        else:
            result = playground.compare_stored(
                _stored(data_dir, name, request.map()), query, k=request.k, approx=request.approx()
            )
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    return _search_response(result, k=request.k, approx=request.approx())


@router.post(
    "/api/playground/stored/{name}/live-search",
    dependencies=[Depends(data_api.only_own_page)],
    responses={
        **STORED_ERRORS,
        403: {
            "model": ErrorResponse,
            "description": "The server listens on a network, or another website sent the request.",
        },
        502: {"model": ErrorResponse, "description": "The source gives no answer, and why."},
        503: {"model": ErrorResponse, "description": "The model for questions cannot be used."},
    },
)
def live_search(
    name: DatasetName, request: LiveSearchRequest, data_dir: DataDir, http: Request
) -> LiveSearchResponse:
    """Send one search to the database behind a copy, and compare its answer with the right one.

    The address is the one that the copy came from, and the key is the one that the user gave for
    it. Only reads. The search is not timed.
    """
    _use_request_faiss_threads()
    start = request.start()
    try:
        manifest = read_manifest(data_dir, name)
        if isinstance(start, str):
            question = _question(http, data_dir, name, start)
            vector, _ = playground.question_vector(data_dir, name, question)
        else:
            vector = playground.spot_vector(_stored(data_dir, name, request.map()), start)
        result = live.live_search(
            manifest,
            vector[0],
            k=request.k,
            hnsw_ef=request.hnsw_ef,
            api_key=http.app.state.source_keys.get(live.source_url(manifest)),
        )
    except SourceError as error:
        raise HTTPException(502, str(error)) from error
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    lost = set(result.lost)
    return LiveSearchResponse(
        k=request.k,
        exact=[
            LiveTextOut(rank=rank, score=hit.score, text=hit.text, lost=hit.id in lost)
            for rank, hit in enumerate(result.exact, start=1)
        ],
        instead=[
            LiveTextOut(rank=hit.rank, score=hit.score, text=hit.text, lost=False)
            for hit in result.instead
        ],
        n_points=result.n_points,
        n_indexed=result.n_indexed,
    )


@router.post(
    "/api/playground/stored/{name}/relevance",
    dependencies=[Depends(data_api.only_own_page)],
    responses={
        **STORED_ERRORS,
        403: {
            "model": ErrorResponse,
            "description": "The server listens on a network, or another website sent the request.",
        },
        409: {"model": ErrorResponse, "description": "No account at the provider is known."},
        502: {
            "model": ErrorResponse,
            "description": "The provider gives no usable answer, and why.",
        },
    },
)
def stored_relevance(
    name: DatasetName, request: RelevanceRequest, data_dir: DataDir, http: Request
) -> RelevanceResponse:
    """Ask a hosted model how relevant some chunks are to a question.

    Sends the question and the texts that were not rated for it yet to the provider. Apart from
    the search, so that no search waits for the provider or fails with it.
    """
    reranker = relevance.open_reranker(http.app.state.reranker_account)
    if reranker is None:
        raise HTTPException(
            409,
            "no Cloudflare account is known: give your account ID and API token, or set "
            f"{relevance.ACCOUNT_VARIABLE} and {relevance.TOKEN_VARIABLE} for the server",
        )
    cache: relevance.RelevanceCache = http.app.state.relevance_cache
    rows = list(dict.fromkeys(request.rows))
    try:
        n_rows = source_vector_count(read_manifest(data_dir, name))
        if max(rows) >= n_rows:
            raise ValueError(f"{name!r} has no row {max(rows)}: its rows are 0 to {n_rows - 1}")
        passages = read_passages(data_dir, name, rows)
        if passages is None:
            raise ValueError(f"dataset {name!r} holds no text to rate")
        rated = cache.rate(reranker, request.question, [p.text for p in passages])
    except relevance.RelevanceError as error:
        raise HTTPException(502, str(error)) from error
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    return RelevanceResponse(
        chunks=[
            RatedChunkOut(row=row, relevance=score)
            for row, score in zip(rows, rated.scores, strict=True)
        ],
        n_sent=rated.n_sent,
    )


@router.get(
    "/api/playground/stored/{name}/advice",
    responses={
        404: {
            "model": ErrorResponse,
            "description": "No stored dataset has this name, or `vecbench advise` has not run on "
            "it yet.",
        },
        409: {
            "model": ErrorResponse,
            "description": "The dataset's vectors are not the ones the advice was measured on.",
        },
        500: {"model": ErrorResponse, "description": "The dataset or its advice is unusable."},
    },
)
def stored_advice(
    name: DatasetName,
    data_dir: DataDir,
    target_recall: Annotated[
        float,
        Query(gt=0, le=1, description="The recall@k a fast index must reach."),
    ] = DEFAULT_TARGET_RECALL,
) -> Advice:
    """Read only: the advice comes from the last `vecbench advise` run on this dataset."""
    try:
        manifest = read_manifest(data_dir, name)
    except (FileNotFoundError, ValueError) as error:
        raise _stored_error(error) from error
    command = f"run `vecbench advise --dataset {name}`"
    try:
        result = load_result(advice_path(data_dir, name))
    except FileNotFoundError as error:
        raise HTTPException(404, f"no advice for {name!r} yet: {command}") from error
    except InvalidResultError as error:
        logger.error("unusable advice for %s: %s", name, error)
        raise HTTPException(500, f"the advice for {name!r} is unusable: {command}") from error
    if result.dataset.sha256 != manifest.sha256:
        raise HTTPException(
            409, f"the vectors of {name!r} changed after the advice was measured: {command} again"
        )
    return advise(result, target_recall)


def _search_response(
    result: Comparison, *, k: int, approx: HnswSearch | IvfSearch
) -> SearchResponse:
    cells = result.cells
    return SearchResponse(
        metric=result.metric,
        k=k,
        query=list(result.query),
        approx_index="ivf" if isinstance(approx, IvfSearch) else "hnsw",
        exact=NeighborsOut(ids=result.exact.ids, scores=result.exact.scores),
        approx=NeighborsOut(ids=result.approx.ids, scores=result.approx.scores),
        matched_ids=result.matched_ids,
        missed_ids=result.missed_ids,
        incorrect_ids=result.incorrect_ids,
        recall=result.recall,
        n_searched=result.n_searched,
        positions=None
        if result.positions is None
        else [
            ResultPositionOut(row=row, point=list(p)) for row, p in sorted(result.positions.items())
        ],
        map_recall=result.map_recall,
        empty_slots=result.empty_slots,
        embed_ms=result.embed_ms,
        passages=None
        if result.passages is None
        else [
            ResultPassageOut(row=row, id=p.id, text=p.text) for row, p in result.passages.items()
        ],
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


@asynccontextmanager
async def _stop_jobs_at_the_end(app: FastAPI) -> AsyncIterator[None]:
    yield
    app.state.jobs.close()


def create_app(
    *, results_dir: Path, data_dir: Path, web_dir: Path | None = None, local: bool = False
) -> FastAPI:
    """Build the API. Every request that runs FAISS uses ``REQUEST_FAISS_THREADS`` OpenMP threads.

    Only the published results (``vecbench.results.PUBLICATIONS``) in ``results_dir`` are
    served; a request names one by its preset and never names a file. The playground reads the
    stored datasets in ``data_dir``; a request names one by its dataset name, which cannot
    name a path.

    ``local`` says that only this computer can reach the server. Without it, the routes that look
    at a source, start a job or change the data folder refuse every request.

    When ``web_dir`` holds a built frontend (``index.html``), it is served at ``/`` after the
    API routes, so ``/api/...`` always reaches the API.
    """
    app = FastAPI(
        title="vecbench",
        version="0.1.0",
        description=(
            "Exact versus approximate vector search (HNSW and IVF): a 2-D and 3-D playground "
            "on synthetic data or on stored datasets, and benchmark results."
        ),
        exception_handlers={RequestValidationError: _validation_error},
        lifespan=_stop_jobs_at_the_end,
    )
    app.state.results_dir = results_dir
    app.state.data_dir = data_dir
    app.state.local = local
    app.state.jobs = JobRunner()
    # The keys that users typed for their own models, by its address: in memory only.
    app.state.model_keys = {}
    # The keys of the databases that copies came from, by the address of the server: the same.
    app.state.source_keys = {}
    # The account that the user typed for the relevance of chunks, and its answers: the same.
    app.state.reranker_account = None
    app.state.relevance_cache = relevance.RelevanceCache()
    app.include_router(router)
    app.include_router(data_api.router)
    if web_dir is not None and (web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
