"""Educational 2-D playground: exact versus approximate (HNSW or IVF) search, Euclidean distance.

Two dimensions make neighbors visible on screen, so the playground uses Euclidean (L2)
distance: "near on screen" means "near in the search". The benchmark uses cosine similarity
on 128-d vectors; cosine in 2-D would project every point onto the unit circle. HNSW finds
neighbors far more easily in 2-D than in 128-D, so misses appear only with small ``M`` and
``efConstruction``; the defaults are chosen so that some misses are visible. IVF misses a
true neighbor whenever it lies in a cell that the search does not scan, which is easy to see
in 2-D: the defaults scan one of 32 cells.
"""

import time
from dataclasses import dataclass

import faiss
import numpy as np

from vecbench.bench import check_search_output
from vecbench.datasets import SyntheticData, make_dataset
from vecbench.metrics import Summary, summarize
from vecbench.search import (
    HnswParams,
    IvfParams,
    Metric,
    Vectors,
    build_index,
    make_searcher,
    prepare,
)

TIMING_REPEATS = 25
MIN_POINTS_PER_CELL = 39
"""FAISS k-means asks for at least this many training points per IVF cell."""


@dataclass(frozen=True)
class Bounds:
    min: float
    max: float


# Probe P3 (i7-1265U, 1 thread): a request at these upper limits took about 0.5 s, including
# extra work the API does not do; 20,000 points with M=64 and efConstruction 512 took 5 s.
LIMITS: dict[str, Bounds] = {
    "n_points": Bounds(100, 10_000),
    "n_clusters": Bounds(1, 30),
    "spread": Bounds(0.02, 1.0),
    "k": Bounds(1, 50),
    "m": Bounds(2, 32),
    "ef_construction": Bounds(2, 200),
    "ef_search": Bounds(1, 512),
    # 256 cells x 39 points fill the largest dataset. A probe at these upper limits (10,000
    # points, nlist 256, nprobe 256, k 50) took 0.12 s for training, adding and the searches.
    "nlist": Bounds(1, 256),
    "nprobe": Bounds(1, 256),
}

# With these defaults HNSW recall@10 was about 0.90 over 200 random queries (probe P3), so a
# few clicks show missed neighbors; raising M or efConstruction removes them. IVF with 32 cells
# and nprobe 1 reached recall@10 0.81 over 200 uniform random queries, with misses on 56% of
# them; nprobe 2 reached 0.97 and nprobe 4 reached 1.00.
DEFAULTS: dict[str, float] = {
    "seed": 7,
    "n_points": 3_000,
    "n_clusters": 12,
    "spread": 0.15,
    "k": 10,
    "m": 3,
    "ef_construction": 8,
    "ef_search": 10,
    "nlist": 32,
    "nprobe": 1,
}


@dataclass(frozen=True)
class PlaygroundDataset:
    seed: int
    n_points: int
    n_clusters: int
    spread: float


@dataclass(frozen=True)
class HnswSearch:
    params: HnswParams
    ef_search: int


@dataclass(frozen=True)
class IvfSearch:
    params: IvfParams
    nprobe: int


@dataclass(frozen=True)
class Neighbors:
    ids: list[int]
    distances: list[float]
    """Euclidean distances, nearest first."""


@dataclass(frozen=True)
class IvfCells:
    """The k-means cells of an IVF index, as FAISS stores and scans them."""

    centroids: list[tuple[float, float]]
    """Cell centers, indexed by cell id."""
    cell_of_point: list[int]
    """The cell (inverted list) that holds each point."""
    searched_cells: list[int]
    """The ``nprobe`` cells nearest to the query, nearest first: the cells the search scans."""
    points_compared: int
    """Distances the IVF search computed: every cell center plus every point in the scanned
    cells."""


@dataclass(frozen=True)
class Comparison:
    exact: Neighbors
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
    cells: IvfCells | None
    """Set for IVF only."""
    exact_us: Summary
    approx_us: Summary
    repeats: int


def generate(spec: PlaygroundDataset) -> SyntheticData:
    """The 2-D points for a playground dataset (no queries: the user clicks them)."""
    return make_dataset(
        n_base=spec.n_points,
        n_queries=0,
        dim=2,
        n_clusters=spec.n_clusters,
        spread=spec.spread,
        seed=spec.seed,
    )


def compare(
    spec: PlaygroundDataset,
    query: tuple[float, float],
    *,
    k: int,
    approx: HnswSearch | IvfSearch,
) -> Comparison:
    """Search one query with an exact index and an HNSW or IVF index on the same 2-D points.

    Each search is timed ``TIMING_REPEATS`` times, alternating exact and approximate. The
    timings describe one query on this machine; they are not benchmark results.
    """
    base = prepare(generate(spec).base, Metric.L2)
    point = prepare(np.array([query], dtype=np.float64), Metric.L2)
    exact_search = make_searcher(build_index(base, Metric.L2).index, k=k)
    index = build_index(base, Metric.L2, approx.params).index
    if isinstance(approx, HnswSearch):
        approx_search = make_searcher(index, k=k, ef_search=approx.ef_search)
    else:
        approx_search = make_searcher(index, k=k, nprobe=approx.nprobe)

    exact_ns: list[float] = []
    approx_ns: list[float] = []
    for _ in range(TIMING_REPEATS):
        for search, samples in ((exact_search, exact_ns), (approx_search, approx_ns)):
            start = time.perf_counter_ns()
            search(point)
            samples.append(time.perf_counter_ns() - start)

    exact, found = exact_search(point), approx_search(point)
    check_search_output(exact.ids, 1, k)
    # Only IVF may leave slots empty: when the scanned cells hold fewer than k points.
    empty = check_search_output(found.ids, 1, k, allow_missing=isinstance(approx, IvfSearch))
    filled = found.ids[0] >= 0
    exact_ids = [int(i) for i in exact.ids[0]]
    approx_ids = [int(i) for i in found.ids[0][filled]]
    exact_set, approx_set = set(exact_ids), set(approx_ids)
    matched = [i for i in exact_ids if i in approx_set]
    cells = _ivf_cells(index, base, point, approx.nprobe) if isinstance(approx, IvfSearch) else None

    def euclidean(squared: np.ndarray) -> list[float]:
        return [float(d) for d in np.sqrt(np.maximum(squared, 0.0))]

    return Comparison(
        exact=Neighbors(ids=exact_ids, distances=euclidean(exact.distances[0])),
        approx=Neighbors(ids=approx_ids, distances=euclidean(found.distances[0][filled])),
        matched_ids=matched,
        missed_ids=[i for i in exact_ids if i not in approx_set],
        incorrect_ids=[i for i in approx_ids if i not in exact_set],
        recall=len(matched) / k,
        empty_slots=empty,
        cells=cells,
        exact_us=summarize([ns / 1_000 for ns in exact_ns]),
        approx_us=summarize([ns / 1_000 for ns in approx_ns]),
        repeats=TIMING_REPEATS,
    )


def _ivf_cells(index: faiss.Index, base: Vectors, point: Vectors, nprobe: int) -> IvfCells:
    """Read the cells from the index's own coarse quantizer.

    FAISS adds each point to the list of its nearest cell center and scans the lists of the
    ``nprobe`` centers nearest to the query; both lookups use this quantizer, so the cells
    reported here are the cells the search used.
    """
    if not isinstance(index, faiss.IndexIVF):
        raise TypeError(f"expected an IVF index, got {type(index).__name__}")
    quantizer, nlist = index.quantizer, index.nlist
    centers = np.asarray(quantizer.reconstruct_n(0, nlist), dtype=np.float64)
    cell_of_point = quantizer.search(base, 1)[1][:, 0]
    searched = quantizer.search(point, nprobe)[1][0]
    points_in_searched = int(np.isin(cell_of_point, searched).sum())
    return IvfCells(
        centroids=[(float(x), float(y)) for x, y in centers],
        cell_of_point=[int(c) for c in cell_of_point],
        searched_cells=[int(c) for c in searched],
        points_compared=nlist + points_in_searched,
    )
