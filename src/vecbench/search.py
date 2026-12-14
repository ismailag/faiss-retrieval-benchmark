"""FAISS index construction and search: exact (Flat) and approximate (HNSW).

This module owns the meaning of each metric. Cosine similarity is inner product on
L2-normalized vectors; ``prepare`` is the only way to create ``Vectors``, so callers cannot
search with unnormalized data by accident.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NewType

import faiss
import numpy as np
from numpy.typing import NDArray

Vectors = NewType("Vectors", NDArray[np.float32])
"""2-D, C-contiguous, finite float32 rows, normalized when the metric is cosine."""


class Metric(StrEnum):
    COSINE = "cosine"
    """Inner product on L2-normalized vectors (``IndexFlatIP``). Larger score is closer."""
    L2 = "l2"
    """Squared Euclidean distance (``IndexFlatL2``). Smaller distance is closer."""


@dataclass(frozen=True)
class HnswParams:
    m: int
    """Graph neighbors per node (FAISS ``M``)."""
    ef_construction: int
    """Candidate list size while building the graph."""

    def __post_init__(self) -> None:
        if self.m < 2:
            raise ValueError(f"m must be >= 2, got {self.m}")
        if self.ef_construction < 1:
            raise ValueError(f"ef_construction must be >= 1, got {self.ef_construction}")


@dataclass(frozen=True)
class BuiltIndex:
    index: faiss.Index
    add_seconds: float
    """Wall time of ``index.add`` (graph construction for HNSW). Neither index type trains."""


@dataclass(frozen=True)
class SearchResult:
    distances: NDArray[np.float32]
    """Shape (n_queries, k). Cosine: similarity. L2: squared Euclidean distance."""
    ids: NDArray[np.int64]
    """Shape (n_queries, k). Row indices into the base vectors."""


Searcher = Callable[[Vectors], SearchResult]


def _check_matrix(x: NDArray[Any]) -> None:
    if x.ndim != 2:
        raise ValueError(f"vectors must be a 2-D array, got {x.ndim}-D")
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f"vectors must have a float dtype, got {x.dtype}")
    if not np.isfinite(x).all():
        raise ValueError("vectors must be finite (no NaN or inf)")


def normalize_rows(x: NDArray[Any]) -> NDArray[np.float32]:
    """Return a float32 copy of ``x`` with every row scaled to unit L2 norm."""
    _check_matrix(x)
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("cannot normalize a zero vector")
    return np.ascontiguousarray(x64 / norms, dtype=np.float32)


def prepare(x: NDArray[Any], metric: Metric) -> Vectors:
    """Validate vectors and convert them to the form the metric needs."""
    if metric is Metric.COSINE:
        return Vectors(normalize_rows(x))
    _check_matrix(x)
    return Vectors(np.ascontiguousarray(x, dtype=np.float32))


def build_index(base: Vectors, metric: Metric, hnsw: HnswParams | None = None) -> BuiltIndex:
    """Build an exact Flat index, or an HNSW index when ``hnsw`` is given."""
    dim = base.shape[1]
    faiss_metric = faiss.METRIC_INNER_PRODUCT if metric is Metric.COSINE else faiss.METRIC_L2
    index: faiss.Index
    if hnsw is None:
        index = faiss.IndexFlatIP(dim) if metric is Metric.COSINE else faiss.IndexFlatL2(dim)
    else:
        graph = faiss.IndexHNSWFlat(dim, hnsw.m, faiss_metric)
        graph.hnsw.efConstruction = hnsw.ef_construction
        index = graph
    if not index.is_trained:
        raise RuntimeError(f"{type(index).__name__} unexpectedly needs training")
    start = time.perf_counter()
    index.add(base)
    add_seconds = time.perf_counter() - start
    return BuiltIndex(index=index, add_seconds=add_seconds)


def make_searcher(index: faiss.Index, *, k: int, ef_search: int | None = None) -> Searcher:
    """Validate search parameters once and return a function that runs the search.

    Validation happens here, outside any timed loop, so a benchmark that times the returned
    function measures the FAISS call. HNSW needs ``ef_search >= k``: FAISS 1.16 returns
    missing (-1) ids when ``ef_search < k``.
    """
    if not 1 <= k <= index.ntotal:
        raise ValueError(f"k must be between 1 and the index size {index.ntotal}, got {k}")
    params: faiss.SearchParametersHNSW | None = None
    if isinstance(index, faiss.IndexHNSW):
        if ef_search is None:
            raise ValueError("ef_search is required for an HNSW index")
        if ef_search < k:
            raise ValueError(f"ef_search must be >= k ({k}), got {ef_search}")
        params = faiss.SearchParametersHNSW()
        params.efSearch = ef_search
    elif ef_search is not None:
        raise ValueError("ef_search applies only to HNSW indexes")
    dim = index.d

    def search(queries: Vectors) -> SearchResult:
        if queries.shape[1] != dim:
            raise ValueError(f"query dimension {queries.shape[1]} does not match index {dim}")
        distances, ids = index.search(queries, k, params=params)
        return SearchResult(distances=distances, ids=ids)

    return search


def mean_distance_computations(
    index: faiss.Index, queries: Vectors, *, k: int, ef_search: int
) -> float:
    """Mean number of distance computations per query for an HNSW search.

    Reads FAISS's process-wide HNSW counters, so it must not run concurrently with other
    searches. Use it in a separate, untimed pass.
    """
    search = make_searcher(index, k=k, ef_search=ef_search)
    # The FAISS 1.16 stubs omit cvar.hnsw_stats (they declare it on HNSW, where it does not
    # exist at runtime), so read it through an explicitly untyped reference.
    cvar: Any = faiss.cvar
    stats: faiss.HNSWStats = cvar.hnsw_stats
    before = stats.ndis
    search(queries)
    return (stats.ndis - before) / len(queries)
