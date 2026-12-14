"""Educational 2-D playground: exact versus HNSW search with Euclidean distance.

Two dimensions make neighbors visible on screen, so the playground uses Euclidean (L2)
distance: "near on screen" means "near in the search". The benchmark uses cosine similarity
on 128-d vectors; cosine in 2-D would project every point onto the unit circle. HNSW finds
neighbors far more easily in 2-D than in 128-D, so misses appear only with small ``M`` and
``efConstruction``; the defaults are chosen so that some misses are visible.
"""

import time
from dataclasses import dataclass

import numpy as np

from vecbench.bench import check_search_output
from vecbench.datasets import SyntheticData, make_dataset
from vecbench.metrics import Summary, summarize
from vecbench.search import HnswParams, Metric, build_index, make_searcher, prepare

TIMING_REPEATS = 25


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
}

# With these defaults HNSW recall@10 was about 0.90 over 200 random queries (probe P3), so a
# few clicks show missed neighbors; raising M or efConstruction removes them.
DEFAULTS: dict[str, float] = {
    "seed": 7,
    "n_points": 3_000,
    "n_clusters": 12,
    "spread": 0.15,
    "k": 10,
    "m": 3,
    "ef_construction": 8,
    "ef_search": 10,
}


@dataclass(frozen=True)
class PlaygroundDataset:
    seed: int
    n_points: int
    n_clusters: int
    spread: float


@dataclass(frozen=True)
class Neighbors:
    ids: list[int]
    distances: list[float]
    """Euclidean distances, nearest first."""


@dataclass(frozen=True)
class Comparison:
    exact: Neighbors
    approx: Neighbors
    matched_ids: list[int]
    """In both result lists, in exact rank order."""
    missed_ids: list[int]
    """True neighbors that HNSW did not return, in exact rank order."""
    incorrect_ids: list[int]
    """HNSW results that are not true neighbors, in HNSW rank order."""
    recall: float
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
    hnsw: HnswParams,
    ef_search: int,
) -> Comparison:
    """Search one query with exact and HNSW indexes built on the same 2-D points.

    Each search is timed ``TIMING_REPEATS`` times, alternating exact and HNSW. The timings
    describe one query on this machine; they are not benchmark results.
    """
    base = prepare(generate(spec).base, Metric.L2)
    point = prepare(np.array([query], dtype=np.float64), Metric.L2)
    exact_search = make_searcher(build_index(base, Metric.L2).index, k=k)
    approx_search = make_searcher(
        build_index(base, Metric.L2, hnsw).index, k=k, ef_search=ef_search
    )

    exact_ns: list[float] = []
    approx_ns: list[float] = []
    for _ in range(TIMING_REPEATS):
        for search, samples in ((exact_search, exact_ns), (approx_search, approx_ns)):
            start = time.perf_counter_ns()
            search(point)
            samples.append(time.perf_counter_ns() - start)

    exact, approx = exact_search(point), approx_search(point)
    check_search_output(exact.ids, 1, k)
    check_search_output(approx.ids, 1, k)
    exact_ids = [int(i) for i in exact.ids[0]]
    approx_ids = [int(i) for i in approx.ids[0]]
    exact_set, approx_set = set(exact_ids), set(approx_ids)
    matched = [i for i in exact_ids if i in approx_set]

    def euclidean(squared: np.ndarray) -> list[float]:
        return [float(d) for d in np.sqrt(np.maximum(squared, 0.0))]

    return Comparison(
        exact=Neighbors(ids=exact_ids, distances=euclidean(exact.distances[0])),
        approx=Neighbors(ids=approx_ids, distances=euclidean(approx.distances[0])),
        matched_ids=matched,
        missed_ids=[i for i in exact_ids if i not in approx_set],
        incorrect_ids=[i for i in approx_ids if i not in exact_set],
        recall=len(matched) / k,
        exact_us=summarize([ns / 1_000 for ns in exact_ns]),
        approx_us=summarize([ns / 1_000 for ns in approx_ns]),
        repeats=TIMING_REPEATS,
    )
