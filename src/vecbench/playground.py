"""Educational playground in 2-D or 3-D: exact versus approximate (HNSW or IVF) search.

Two or three dimensions make neighbors visible on screen, so the playground uses Euclidean
(L2) distance: "near on screen" means "near in the search". The benchmark uses cosine
similarity on 100-d and 128-d vectors; cosine in 2-D would project every point onto the unit
circle. HNSW finds neighbors far more easily in 2-D and 3-D than in 100-D, so misses appear
only with small ``M`` and ``efConstruction``; the defaults are chosen so that some misses are
visible. IVF misses a true neighbor whenever it lies in a cell that the search does not scan:
the defaults scan one of 32 cells.

A stored dataset (``vecbench data import``) works the other way round: the search runs on all of
its real vectors (``vecbench.retrieval``), in their full dimension and with cosine similarity,
like the benchmark. Only the picture is 2-D or 3-D: a t-SNE map (openTSNE) of a seeded sample of
the normalized vectors, which places vectors that are near in their full dimension near each other
where it can. A result outside the sample is placed on the map afterwards.
Vectors of 64 or 100 dimensions do not fit into 2 or 3 without loss, so the map keeps only part
of each vector's nearest neighbors among its nearest dots, and reports that share: near on the
map is a hint, not the search. The user clicks any spot on the map; the query is a full vector
built from the dots around that spot (``query_vector_at``), so it is a guess at what lies there,
and the search from it is exact. On a dataset whose model is known (``vecbench.question_model``),
the user can also type a question: that model embeds it, so its vector is no guess, and the map
only shows about where it lies.
"""

import dataclasses
import functools
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from vecbench.datasets import SyntheticVectors, make_dataset
from vecbench.embed import EmbeddingError
from vecbench.metrics import Summary, summarize
from vecbench.projection import FittedMap, TsneProjection
from vecbench.projection_quality import (
    Neighbourhood,
    Preservation,
    ProjectionQuality,
    evaluate,
    map_recall,
    neighbourhood,
    preservation,
)
from vecbench.question_model import Question, open_model
from vecbench.retrieval import ONE_THREAD_BUILD, SearchedVectors, open_dataset, searched_rows
from vecbench.search import (
    MIN_POINTS_PER_CELL,
    HnswParams,
    IvfParams,
    Metric,
    Searcher,
    Vectors,
    build_index,
    check_search_output,
    make_searcher,
    prepare,
)
from vecbench.store import (
    Passage,
    check_dataset,
    read_manifest,
    read_passages,
    read_vectors,
    source_vector_count,
)

TIMING_REPEATS = 25
LARGE_TIMING_REPEATS = 5
"""Repeats above ``ONE_THREAD_BUILD`` vectors. Exact search over 100,000 vectors of 1,024
dimensions takes about 50 ms (one probe, i7-1265U), so 25 repeats would take over a second."""
DIMENSIONS = (2, 3)
TSNE_PERPLEXITY = 30
"""t-SNE's neighborhood size (openTSNE's default). t-SNE weighs about three times as many
neighbors of each vector, so a map of fewer vectors uses a smaller one (``_projection``)."""
MIN_MAPPED = 4
"""A map of fewer vectors shows nothing: with 4, t-SNE looks at 3 neighbors of each."""
TSNE_THREADS = 4
"""Threads openTSNE fits a map with. Probe (2026-12-21, GloVe-100, 3,000 vectors, 2-D and 3-D):
1 and 4 threads each gave the same map twice for the same seed. On 10,000 vectors in 3-D, 4
threads took about 80 s and 1 thread 154 s."""
MAP_PROJECTION = TsneProjection(perplexity=TSNE_PERPLEXITY, threads=TSNE_THREADS)
"""How a stored dataset's sample is drawn."""
QUERY_DOTS = 5
"""A clicked spot's query vector averages the vectors of the ``QUERY_DOTS`` dots nearest to it.
Probe (2026-12-21, GloVe-100, the playground's own t-SNE maps, 200 held-out queries placed on
the map with openTSNE's ``transform``, 2-D and 3-D): the share of the real query's 10 nearest
neighbors that the built vector also finds. On the samples with seeds 7 and 11, 5 dots found
more than 1, 10, 15, 20 or 30 in 11 of 12 cases, and more than 15 in all 12; on seed 23, which
only checked the choice, 5 found the most in 4 of 6 cases (one a tie). 5 dots found 0.26-0.29,
0.23-0.28 and 0.23-0.25 with 1,000, 3,000 and 10,000 vectors; 30 dots 0.25-0.28, 0.20-0.26 and
0.20-0.23. On the UMAP maps used before, the best rule found about 0.10 with 10,000 vectors."""
QUALITY_QUERIES = 1_000
"""A map's quality (``projection_quality``) is measured over this many of its first sampled
vectors. The sample is a seeded random draw, so they are a random subset. Probe (2026-12-21,
GloVe-100, 10,000 vectors): all 10,000 as queries took 12 s, so 1,000 take about 1 s."""
MAP_CACHE_SIZE = 4
"""t-SNE maps kept in memory, so that each search does not refit the map it is drawn on."""
KEPT_PLACES = 2_000
"""Above this many kept places, a map forgets them before it places more vectors."""
PRESERVATION_K_MAX = 200
"""The largest neighbourhood whose preservation is measured per vector: about twice the 90
neighbours that t-SNE weighs with ``TSNE_PERPLEXITY`` 30. A smaller sample stops below half its
size, as ``projection_quality.evaluate`` does."""


@dataclass(frozen=True)
class Bounds:
    """The smallest and the largest accepted value of one parameter."""

    min: float
    max: float


@dataclass(frozen=True)
class PlaygroundLimits:
    """The accepted range of every bounded playground parameter."""

    n_points: Bounds
    n_clusters: Bounds
    spread: Bounds
    k: Bounds
    m: Bounds
    ef_construction: Bounds
    ef_search: Bounds
    nlist: Bounds
    nprobe: Bounds


@dataclass(frozen=True)
class PlaygroundDefaults:
    """The starting value of every playground parameter."""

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


# Probe P3 (i7-1265U, 1 thread): a request at these upper limits took about 0.5 s, including
# extra work the API does not do; 20,000 points with M=64 and efConstruction 512 took 5 s.
LIMITS = PlaygroundLimits(
    n_points=Bounds(100, 10_000),
    n_clusters=Bounds(1, 30),
    spread=Bounds(0.02, 1.0),
    k=Bounds(1, 50),
    m=Bounds(2, 32),
    ef_construction=Bounds(2, 200),
    ef_search=Bounds(1, 512),
    # 256 cells x 39 points fill the largest dataset. A probe at these upper limits (10,000
    # points, nlist 256, nprobe 256, k 50) took 0.12 s for training, adding and the searches.
    nlist=Bounds(1, 256),
    nprobe=Bounds(1, 256),
)

# One set of defaults for 2-D and 3-D, so switching shows that a third dimension alone causes
# more misses. Probe (2026-12-16, 200 queries uniform in the bounding box of the points,
# recall@10): HNSW with these defaults 0.72 in 2-D (a miss on 62% of the queries) and 0.56 in
# 3-D (90%); M 16 and efConstruction 100 reach 0.997 in both. IVF with 32 cells: nprobe 1 gives
# 0.81 in 2-D and 0.77 in 3-D, nprobe 2 gives 0.97 and 0.95, nprobe 4 gives 1.00 and 0.99.
DEFAULTS = PlaygroundDefaults(
    dim=2,
    seed=7,
    n_points=3_000,
    n_clusters=12,
    spread=0.15,
    k=10,
    m=3,
    ef_construction=8,
    ef_search=10,
    nlist=32,
    nprobe=1,
)

# A stored dataset holds someone's real data, so its limits cover the settings that vector
# databases run with, and its defaults are normal ones: the weak graph above, which shows misses
# in 2-D, would only make good data look bad. Probe (2026-12-23, 3,000 GloVe-100 vectors, 200 of
# its queries, recall@10): M 3 and efConstruction 8 with efSearch 10 gave 0.14, M 16 and
# efConstruction 100 with efSearch 100 gave 0.995.
STORED_LIMITS = dataclasses.replace(
    LIMITS,
    m=Bounds(2, 64),
    ef_construction=Bounds(2, 512),
    ef_search=Bounds(1, 1_024),
    nlist=Bounds(1, 1_024),
    nprobe=Bounds(1, 1_024),
)
STORED_DEFAULTS = dataclasses.replace(
    DEFAULTS, m=16, ef_construction=100, ef_search=100, nlist=64, nprobe=8
)


@dataclass(frozen=True)
class PlaygroundDataset:
    seed: int
    n_points: int
    n_clusters: int
    spread: float
    dim: int = 2
    """2 or 3: the number of coordinates of every point and of the query."""

    def __post_init__(self) -> None:
        if self.dim not in DIMENSIONS:
            raise ValueError(f"dim must be 2 or 3, got {self.dim}")


@dataclass(frozen=True)
class StoredPlayground:
    """A stored dataset, with a seeded sample of it drawn on a ``dim``-D (2 or 3) t-SNE map."""

    root: Path
    name: str
    seed: int
    n_points: int
    """Vectors to draw; capped at the number that a search reads."""
    dim: int = 2
    """2 or 3: the dimensions of the map, not of the vectors."""

    def __post_init__(self) -> None:
        if self.dim not in DIMENSIONS:
            raise ValueError(f"dim must be 2 or 3, got {self.dim}")


@dataclass(frozen=True)
class HnswSearch:
    params: HnswParams
    ef_search: int

    def searcher(self, index: faiss.Index, k: int) -> Searcher:
        return make_searcher(index, k=k, ef_search=self.ef_search)


@dataclass(frozen=True)
class IvfSearch:
    params: IvfParams
    nprobe: int

    def searcher(self, index: faiss.Index, k: int) -> Searcher:
        return make_searcher(index, k=k, nprobe=self.nprobe)


@dataclass(frozen=True)
class Neighbors:
    ids: list[int]
    scores: list[float]
    """Nearest first: Euclidean distances (L2) or cosine similarities (cosine)."""


@dataclass(frozen=True)
class IvfCells:
    """The k-means cells of an IVF index, as FAISS stores and scans them."""

    centroids: list[tuple[float, ...]]
    """Cell centers, indexed by cell id, with one coordinate per dimension of the view (map
    coordinates for a stored dataset)."""
    cell_of_point: list[int]
    """The cell (inverted list) that holds each drawn point."""
    searched_cells: list[int]
    """The ``nprobe`` cells nearest to the query, nearest first: the cells the search scans."""
    points_compared: int
    """Distances the IVF search computed: every cell center plus every point in the scanned
    cells."""


@dataclass(frozen=True)
class Comparison:
    metric: Metric
    query: tuple[float, ...]
    """The query on the view: itself for synthetic data; for a stored dataset the clicked spot on
    the map, or the place where the map puts a question. Empty without a map."""
    exact: Neighbors
    """Ids are point indexes for synthetic data, and dataset rows for a stored dataset."""
    approx: Neighbors
    """Only the filled result slots: IVF returns fewer than k when the scanned cells hold
    fewer than k points."""
    matched_ids: list[int]
    """In both result lists, in exact rank order."""
    missed_ids: list[int]
    """True neighbors that the approximate search did not return, in exact rank order."""
    incorrect_ids: list[int]
    """Approximate results that are not true neighbors, in approximate rank order."""
    recall: float
    """Matched / k: an empty slot counts as a miss, as in the benchmark."""
    empty_slots: int
    n_searched: int
    """The vectors that both searches ran on."""
    cells: IvfCells | None
    """Set for IVF only."""
    positions: dict[int, tuple[float, ...]] | None
    """Stored datasets only: where the map puts each vector in either result list, by row. None
    without a map."""
    map_recall: float | None
    """Stored datasets only: the share of the exact neighbors among the k dots drawn nearest the
    query (``projection_quality.map_recall``). None when the map does not draw every searched
    vector: a neighbor that has no dot says nothing about the map. Synthetic points are their own
    view."""
    embed_ms: float | None
    """Questions only: the time the model took to turn the question into its vector, once."""
    passages: dict[int, Passage] | None
    """Stored datasets with text only: the text of every vector in either result list."""
    exact_us: Summary
    approx_us: Summary
    repeats: int


@dataclass(frozen=True)
class StoredView:
    points: NDArray[np.float64]
    """The sampled vectors on the map: shape (n, dim of the view)."""
    rows: NDArray[np.int64]
    """The dataset row of each point, ascending."""
    quality: ProjectionQuality
    """How much of each vector's neighbourhood (cosine, full dimension) the map keeps among its
    nearest dots, over the first ``QUALITY_QUERIES`` sampled vectors: how far nearness on the map
    can be trusted."""
    dataset_dim: int
    """The dimension of the vectors, in which the search runs."""
    n_searched: int
    """The vectors that a search reads."""
    n_stored: int
    """The source's vectors in the dataset: more than ``n_searched`` when it is a sample."""


@dataclass(frozen=True)
class _StoredMap:
    base: Vectors
    """The drawn vectors, normalized."""
    view: StoredView
    fitted: FittedMap
    """The fitted map, which places vectors without a dot on it."""
    places: dict[bytes, tuple[float, ...]] = field(default_factory=dict)
    """Where ``fitted`` put a vector, by its bytes: a new efSearch mostly finds the same ones."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    """Held while ``fitted`` places points: concurrent requests share a cached map."""


@dataclass(frozen=True)
class StoredNeighbourhood:
    near: Neighbourhood
    passages: dict[int, Passage] | None
    """The text behind the vector and behind each of its neighbours, by sampled row; None when
    the import kept no text."""


def _stored_map(spec: StoredPlayground) -> _StoredMap:
    """The t-SNE map of a stored-dataset sample.

    Every call checks the files against the manifest's SHA-256 (``store.check_dataset``); only
    the t-SNE fit is cached, keyed by that SHA-256.
    """
    return _tsne_map(spec, check_dataset(spec.root, spec.name).sha256)


def _projection(n: int) -> TsneProjection:
    """``MAP_PROJECTION``, looking at fewer neighbors when ``n`` vectors do not have so many."""
    if n < MIN_MAPPED:
        raise ValueError(f"a map needs at least {MIN_MAPPED} vectors; the dataset has {n}")
    return dataclasses.replace(MAP_PROJECTION, perplexity=min(TSNE_PERPLEXITY, (n - 1) / 3))


@functools.lru_cache(maxsize=MAP_CACHE_SIZE)
def _tsne_map(spec: StoredPlayground, sha256: str) -> _StoredMap:
    """Fit ``MAP_PROJECTION`` on one sample. ``sha256``, the dataset's version, only keys the cache.

    The map uses the sample's seed, so the same sample always gives the same map. Probe
    (2026-12-21, GloVe-100, 2-D, seeds 7 and 11): Barnes-Hut took 2-3 s for 1,000 vectors, 9 s
    for 3,000 and 29 s for 9,000, FFT 15-24, 25 and 32-33 s; the neighbors kept differed by at
    most 0.013, either way.
    """
    manifest = read_manifest(spec.root, spec.name)
    # Only searched vectors are drawn: a dot that no search can find would mislead.
    searched = searched_rows(manifest)
    drawn = np.random.default_rng(spec.seed).choice(
        len(searched), size=min(spec.n_points, len(searched)), replace=False
    )
    rows = searched[np.sort(drawn)]
    base = prepare(read_vectors(spec.root, manifest, rows), Metric.COSINE)
    fitted = _projection(len(base)).fit(base, spec.dim, spec.seed)
    view = StoredView(
        points=fitted.points,
        rows=rows,
        quality=evaluate(base, fitted.points, n_queries=min(QUALITY_QUERIES, len(base))),
        dataset_dim=manifest.dim,
        n_searched=len(searched),
        n_stored=source_vector_count(manifest),
    )
    return _StoredMap(base=base, view=view, fitted=fitted)


def stored_view(spec: StoredPlayground) -> StoredView:
    """The t-SNE map of a stored-dataset sample: its vectors as dots."""
    return _stored_map(spec).view


def stored_preservation(spec: StoredPlayground) -> Preservation:
    """How much of every sampled vector's neighbourhood the t-SNE map keeps, at every ``k``."""
    return _map_preservation(spec, check_dataset(spec.root, spec.name).sha256)


def stored_neighbourhood(spec: StoredPlayground, row: int) -> StoredNeighbourhood:
    """The nearest vectors and the nearest dots of sampled vector ``row``, with their text."""
    sha256 = check_dataset(spec.root, spec.name).sha256
    stored = _tsne_map(spec, sha256)
    near = neighbourhood(stored.base, stored.view.points, _map_preservation(spec, sha256), row)
    dots = sorted({row, *near.space_ids.tolist(), *near.map_ids.tolist()})
    texts = _passages(spec.root, spec.name, stored.view.rows[dots].tolist())
    passages = None if texts is None else dict(zip(dots, texts.values(), strict=True))
    return StoredNeighbourhood(near=near, passages=passages)


def _passages(root: Path, name: str, rows: Iterable[int]) -> dict[int, Passage] | None:
    """The text of each of these dataset rows, by row; None if the dataset has no text."""
    rows = sorted(rows)
    passages = read_passages(root, name, rows)
    return None if passages is None else dict(zip(rows, passages, strict=True))


@functools.lru_cache(maxsize=MAP_CACHE_SIZE)
def _map_preservation(spec: StoredPlayground, sha256: str) -> Preservation:
    """Measure the cached map of ``_tsne_map``, keyed like it; the map is not fitted again."""
    stored = _tsne_map(spec, sha256)
    k_max = min(PRESERVATION_K_MAX, (len(stored.base) - 1) // 2)
    return preservation(stored.base, stored.view.points, k_max=k_max)


def query_vector_at(
    points: NDArray[np.float64], vectors: NDArray[np.float32], at: Sequence[float]
) -> Vectors:
    """The full vector for spot ``at`` of a map: one normalized row.

    A spot on a lossy map has no exact vector, so this is a guess: the average of the vectors of
    the ``QUERY_DOTS`` dots nearest to the spot, each weighted by
    ``exp(-2 d^2 / d_k^2)``, where ``d`` is its distance to the spot and ``d_k`` the distance of
    the farthest of them. Nearer dots count more; the farthest still counts ``exp(-2)``, about
    0.14 of a dot on the spot. ``points[i]`` is where ``vectors[i]`` is drawn.
    """
    count = min(len(points), QUERY_DOTS)
    squared = np.sum((np.asarray(points, dtype=np.float64) - np.asarray(at)) ** 2, axis=1)
    near = np.argpartition(squared, count - 1)[:count]
    # Dots stacked on the spot have a farthest distance of 0: then every one counts 1.
    widest = max(float(squared[near].max()), np.finfo(np.float64).tiny)
    weights = np.exp(-2.0 * squared[near] / widest)
    return prepare((weights @ np.asarray(vectors, dtype=np.float64)[near])[None, :], Metric.COSINE)


def question_vector(root: Path, name: str, question: Question) -> tuple[Vectors, float]:
    """The question's vector as one normalized row, and the milliseconds the model took."""
    model, dim = question.model, read_manifest(root, name).dim
    embedder = open_model(root, model, question.api_key)
    start = time.perf_counter()
    vector = embedder.embed([model.question_prefix + question.text]).vectors
    embed_ms = (time.perf_counter() - start) * 1_000
    if vector.shape[1] != dim:
        raise EmbeddingError(
            f"{model.name} gave {vector.shape[1]:,} numbers for the question, but the vectors of "
            f"{name!r} have {dim:,}: check the model again"
        )
    return prepare(vector, Metric.COSINE), embed_ms


def _place(
    stored: _StoredMap, vectors: Sequence[NDArray[np.float32]]
) -> list[list[tuple[float, ...]]]:
    """Where the fitted map draws new vectors: one list of places per array of ``vectors``.

    One call for all new ones: openTSNE takes 0.4 to 1 s whether it places 1 vector or 50, and a
    vector's place does not depend on the others (probes, 2026-12-23).
    """
    together = np.concatenate(vectors)
    keys = [vector.tobytes() for vector in together]
    with stored.lock:
        if len(stored.places) > KEPT_PLACES:
            stored.places.clear()
        new = {key: i for i, key in enumerate(keys) if key not in stored.places}
        if new:
            placed = stored.fitted.transform(together[list(new.values())]).tolist()
            stored.places.update(zip(new, map(tuple, placed), strict=True))
        places = iter([stored.places[key] for key in keys])
    return [[next(places) for _ in v] for v in vectors]


def spot_vector(spec: StoredPlayground, query: Sequence[float]) -> Vectors:
    """The full vector of a spot on the map, built from the dots around it, as one row."""
    if len(query) != spec.dim:
        raise ValueError(f"the query has {len(query)} coordinates; the map has {spec.dim}")
    stored = _stored_map(spec)
    return query_vector_at(stored.view.points, stored.base, query)


def _search_all(
    root: Path, name: str, point: Vectors, *, k: int, approx: HnswSearch | IvfSearch
) -> tuple[Comparison, SearchedVectors, faiss.Index]:
    """Search all vectors of a stored dataset, exactly and with the fast index. The ids are those
    of the indexes."""
    data = open_dataset(root, name)
    if isinstance(approx, IvfSearch) and approx.params.nlist * MIN_POINTS_PER_CELL > len(data.rows):
        raise ValueError(
            f"nlist {approx.params.nlist} needs at least {MIN_POINTS_PER_CELL} points per cell; "
            f"the search has {len(data.rows)} points"
        )
    index = data.fast(approx.params)
    result = _compare(data.exact, index, point, Metric.COSINE, k=k, approx=approx)
    return result, data, index


def answer_question(
    root: Path, name: str, question: Question, *, k: int, approx: HnswSearch | IvfSearch
) -> Comparison:
    """Search all vectors of a stored dataset for a question, like ``compare_stored``, but without
    its map, which can take a minute to draw: nothing in the result has a place."""
    point, embed_ms = question_vector(root, name, question)
    result, data, index = _search_all(root, name, point, k=k, approx=approx)
    cells = (
        dataclasses.replace(
            _ivf_cells(index, Vectors(point[:0]), point, approx.nprobe), centroids=[]
        )
        if isinstance(approx, IvfSearch)
        else None
    )
    result = _with_rows(result, data)
    return dataclasses.replace(
        result,
        query=(),
        cells=cells,
        passages=_passages(root, name, {*result.exact.ids, *result.approx.ids}),
        embed_ms=embed_ms,
    )


def compare_stored(
    spec: StoredPlayground,
    query: Sequence[float] | Question,
    *,
    k: int,
    approx: HnswSearch | IvfSearch,
) -> Comparison:
    """Search all vectors of a stored dataset from a spot on its map or for a question.

    A spot (map coordinates) gets a vector built from the dots around it (``query_vector_at``)
    and is returned as clicked. A question gets its own vector from its model and is returned
    where the map puts that vector. Exact and approximate search run in
    the vectors' full dimension with cosine similarity (``vecbench.retrieval``: up to
    ``MAX_SEARCHED`` vectors). The results and the IVF cell centers are returned with their
    places on the map.
    """
    # Before the map of a question, which can take a minute: the model may not answer.
    embed_ms: float | None = None
    if isinstance(query, Question):
        spot = None
        point, embed_ms = question_vector(spec.root, spec.name, query)
    else:
        spot, point = query, spot_vector(spec, query)
    result = _compare_on_map(spec, _stored_map(spec), point, spot, k=k, approx=approx)
    return dataclasses.replace(result, embed_ms=embed_ms)


def _compare_on_map(
    spec: StoredPlayground,
    stored: _StoredMap,
    point: Vectors,
    spot: Sequence[float] | None,
    *,
    k: int,
    approx: HnswSearch | IvfSearch,
) -> Comparison:
    """Search for ``point``, which is drawn at ``spot``, or where the map puts it if None."""
    result, data, index = _search_all(spec.root, spec.name, point, k=k, approx=approx)
    cells = (
        _ivf_cells(index, stored.base, point, approx.nprobe)
        if isinstance(approx, IvfSearch)
        else None
    )

    found = np.array(sorted({*result.exact.ids, *result.approx.ids}), dtype=np.int64)
    rows, drawn = data.rows[found], stored.view.rows
    has_dot = np.isin(rows, drawn)
    centroids = np.array([] if cells is None else cells.centroids, dtype=np.float32)
    query, places, centers = _place(
        stored,
        [
            point if spot is None else point[:0],
            data.vectors()[found[~has_dot]],
            centroids.reshape(-1, point.shape[1]),
        ],
    )
    at = tuple(float(v) for v in spot) if spot is not None else query[0]
    dots = stored.view.points[np.searchsorted(drawn, rows[has_dot])].tolist()
    positions = dict(zip(rows[has_dot].tolist(), map(tuple, dots), strict=True))
    positions.update(zip(rows[~has_dot].tolist(), places, strict=True))
    return dataclasses.replace(
        _with_rows(result, data),
        query=at,
        positions=positions,
        cells=None if cells is None else dataclasses.replace(cells, centroids=centers),
        # Drawn and searched vectors are the same ones here, so their ids are too.
        map_recall=map_recall(result.exact.ids, stored.view.points, at)
        if len(drawn) == len(data.rows)
        else None,
        passages=_passages(spec.root, spec.name, positions),
    )


def _with_rows(result: Comparison, data: SearchedVectors) -> Comparison:
    """``result`` with dataset rows in the place of index ids."""

    def rows(ids: list[int]) -> list[int]:
        return [int(row) for row in data.rows[ids]]

    return dataclasses.replace(
        result,
        exact=Neighbors(ids=rows(result.exact.ids), scores=result.exact.scores),
        approx=Neighbors(ids=rows(result.approx.ids), scores=result.approx.scores),
        matched_ids=rows(result.matched_ids),
        missed_ids=rows(result.missed_ids),
        incorrect_ids=rows(result.incorrect_ids),
    )


def generate(spec: PlaygroundDataset) -> SyntheticVectors:
    """The points of a playground dataset (no queries: the user picks them)."""
    return make_dataset(
        n_base=spec.n_points,
        n_queries=0,
        dim=spec.dim,
        n_clusters=spec.n_clusters,
        spread=spec.spread,
        seed=spec.seed,
    )


def compare(
    spec: PlaygroundDataset,
    query: Sequence[float],
    *,
    k: int,
    approx: HnswSearch | IvfSearch,
) -> Comparison:
    """Search one query with an exact index and an HNSW or IVF index on the same points.

    Each search is timed ``TIMING_REPEATS`` times, alternating exact and approximate. The
    timings describe one query on this machine; they are not benchmark results.
    """
    if len(query) != spec.dim:
        raise ValueError(
            f"the query has {len(query)} coordinates; the points have {spec.dim} dimensions"
        )
    base = prepare(generate(spec).base, Metric.L2)
    point = prepare(np.array([query], dtype=np.float64), Metric.L2)
    index = build_index(base, Metric.L2, approx.params).index
    result = _compare(
        build_index(base, Metric.L2).index, index, point, Metric.L2, k=k, approx=approx
    )
    return dataclasses.replace(
        result,
        query=tuple(float(v) for v in query),
        cells=_ivf_cells(index, base, point, approx.nprobe)
        if isinstance(approx, IvfSearch)
        else None,
    )


def _compare(
    exact_index: faiss.Index,
    index: faiss.Index,
    point: Vectors,
    metric: Metric,
    *,
    k: int,
    approx: HnswSearch | IvfSearch,
) -> Comparison:
    """Search ``point`` with an exact and an approximate index on the same vectors.

    Ids are index ids. The caller adds what belongs to its view: the query's place and the cells.
    """
    exact_search = make_searcher(exact_index, k=k)
    approx_search = approx.searcher(index, k)
    n_searched = exact_index.ntotal
    repeats = TIMING_REPEATS if n_searched <= ONE_THREAD_BUILD else LARGE_TIMING_REPEATS
    exact_us, approx_us = _time_alternating(exact_search, approx_search, point, repeats)

    ivf = isinstance(approx, IvfSearch)
    exact, found = exact_search(point), approx_search(point)
    check_search_output(exact.ids, 1, k)
    # Only IVF may leave slots empty: when the scanned cells hold fewer than k points.
    empty = check_search_output(found.ids, 1, k, allow_missing=ivf)
    filled = found.ids[0] >= 0
    exact_ids = [int(i) for i in exact.ids[0]]
    approx_ids = [int(i) for i in found.ids[0][filled]]
    matched, missed, incorrect = _diff_ids(exact_ids, approx_ids)
    return Comparison(
        metric=metric,
        query=(),
        exact=Neighbors(ids=exact_ids, scores=_scores(exact.distances[0], metric)),
        approx=Neighbors(ids=approx_ids, scores=_scores(found.distances[0][filled], metric)),
        matched_ids=matched,
        missed_ids=missed,
        incorrect_ids=incorrect,
        recall=len(matched) / k,
        empty_slots=empty,
        n_searched=n_searched,
        cells=None,
        positions=None,
        map_recall=None,
        embed_ms=None,
        passages=None,
        exact_us=exact_us,
        approx_us=approx_us,
        repeats=repeats,
    )


def _time_alternating(
    exact_search: Searcher, approx_search: Searcher, point: Vectors, repeats: int
) -> tuple[Summary, Summary]:
    """Time each search ``repeats`` times, alternating them; summaries in µs."""
    exact_ns: list[float] = []
    approx_ns: list[float] = []
    for _ in range(repeats):
        for search, samples in ((exact_search, exact_ns), (approx_search, approx_ns)):
            start = time.perf_counter_ns()
            search(point)
            samples.append(time.perf_counter_ns() - start)
    return (
        summarize([ns / 1_000 for ns in exact_ns]),
        summarize([ns / 1_000 for ns in approx_ns]),
    )


def _diff_ids(exact_ids: list[int], approx_ids: list[int]) -> tuple[list[int], ...]:
    """Matched and missed ids in exact rank order, and incorrect ids in approximate order."""
    exact_set, approx_set = set(exact_ids), set(approx_ids)
    return (
        [i for i in exact_ids if i in approx_set],
        [i for i in exact_ids if i not in approx_set],
        [i for i in approx_ids if i not in exact_set],
    )


def _scores(faiss_scores: NDArray[np.float32], metric: Metric) -> list[float]:
    """Cosine similarities as FAISS returns them; Euclidean distances from FAISS's squared L2
    distances (clipped at 0 for rounding)."""
    if metric is Metric.COSINE:
        return [float(d) for d in faiss_scores]
    return [float(d) for d in np.sqrt(np.maximum(faiss_scores, 0.0))]


def _ivf_cells(index: faiss.Index, drawn: Vectors, point: Vectors, nprobe: int) -> IvfCells:
    """Read the cells from the index's own coarse quantizer, and the cell of each drawn vector.

    FAISS adds each point to the list of its nearest cell center and scans the lists of the
    ``nprobe`` centers nearest to the query; both lookups use this quantizer, so the cells
    reported here are the cells the search used.
    """
    if not isinstance(index, faiss.IndexIVF):
        raise TypeError(f"expected an IVF index, got {type(index).__name__}")
    quantizer, nlist, lists = index.quantizer, index.nlist, index.invlists
    if lists is None:
        raise RuntimeError("the IVF index has no inverted lists")
    centers = np.asarray(quantizer.reconstruct_n(0, nlist), dtype=np.float64)
    cell_of_point = quantizer.search(drawn, 1)[1][:, 0]
    searched = quantizer.search(point, nprobe)[1][0]
    points_in_searched = sum(lists.list_size(int(c)) for c in searched)
    return IvfCells(
        centroids=[tuple(float(v) for v in center) for center in centers],
        cell_of_point=[int(c) for c in cell_of_point],
        searched_cells=[int(c) for c in searched],
        points_compared=nlist + points_in_searched,
    )
