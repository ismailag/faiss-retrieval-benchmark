"""FAISS index construction and search: exact (Flat) and approximate (HNSW, IVF).

This module owns the meaning of each metric. Cosine similarity is inner product on
L2-normalized vectors. Create ``Vectors`` with ``prepare``, or by slicing rows of ``Vectors``
that ``prepare`` returned, so that no search runs on unnormalized data by accident.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Literal, NewType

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
    kind: ClassVar[Literal["hnsw"]] = "hnsw"
    m: int
    """Graph neighbors per node (FAISS ``M``)."""
    ef_construction: int
    """Candidate list size while building the graph."""

    def __post_init__(self) -> None:
        if self.m < 2:
            raise ValueError(f"m must be >= 2, got {self.m}")
        if self.ef_construction < 1:
            raise ValueError(f"ef_construction must be >= 1, got {self.ef_construction}")


MIN_POINTS_PER_CELL = 39
"""FAISS k-means asks for at least this many training points per IVF cell."""


@dataclass(frozen=True)
class IvfParams:
    kind: ClassVar[Literal["ivf"]] = "ivf"
    nlist: int
    """Number of inverted lists: the k-means cells that partition the vectors."""

    def __post_init__(self) -> None:
        if self.nlist < 1:
            raise ValueError(f"nlist must be >= 1, got {self.nlist}")


@dataclass(frozen=True)
class BuiltIndex:
    index: faiss.Index
    add_seconds: float
    """Wall time of ``index.add``: graph construction for HNSW, list assignment for IVF."""
    train_seconds: float | None
    """Wall time of ``index.train`` (k-means for IVF). None for indexes that need no training."""


@dataclass(frozen=True)
class SearchResult:
    distances: NDArray[np.float32]
    """Shape (n_queries, k). Cosine: similarity. L2: squared Euclidean distance."""
    ids: NDArray[np.int64]
    """Shape (n_queries, k). Row indices into the base vectors."""


Searcher = Callable[[Vectors], SearchResult]


def check_search_output(
    ids: NDArray[np.int64], n_queries: int, k: int, *, allow_missing: bool = False
) -> int:
    """Check that a timed search returned k ids for every query; return the missing count.

    A missing id (-1) fails the run unless ``allow_missing``: IVF returns them when the
    probed lists hold fewer than k vectors, which is part of what it trades for speed.
    """
    if ids.shape != (n_queries, k):
        raise RuntimeError(f"search returned shape {ids.shape}, expected {(n_queries, k)}")
    missing = int((ids < 0).sum())
    if missing and not allow_missing:
        raise RuntimeError(f"search returned {missing} missing (-1) ids")
    return missing


def check_float_matrix(x: NDArray[Any], what: str = "vectors") -> None:
    """Raise ``ValueError`` unless ``x`` is a 2-D array of a float dtype."""
    if x.ndim != 2:
        raise ValueError(f"{what} must be a 2-D array, got {x.ndim}-D")
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f"{what} must have a float dtype, got {x.dtype}")


def _check_matrix(x: NDArray[Any]) -> None:
    check_float_matrix(x)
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


def _flat_index(dim: int, metric: Metric) -> faiss.Index:
    return faiss.IndexFlatIP(dim) if metric is Metric.COSINE else faiss.IndexFlatL2(dim)


def build_index(
    base: Vectors, metric: Metric, params: HnswParams | IvfParams | None = None
) -> BuiltIndex:
    """Build an exact Flat index, an HNSW graph or an IVF index, chosen by ``params``.

    IVF trains its k-means cells on ``base`` itself, then adds ``base``; training and adding
    are timed separately. The coarse quantizer is an exact Flat index. FAISS trains k-means on
    a seeded sample of at most 256 points per list, so training on one thread is repeatable.
    """
    dim = base.shape[1]
    faiss_metric = faiss.METRIC_INNER_PRODUCT if metric is Metric.COSINE else faiss.METRIC_L2
    index: faiss.Index
    if params is None:
        index = _flat_index(dim, metric)
    elif isinstance(params, HnswParams):
        graph = faiss.IndexHNSWFlat(dim, params.m, faiss_metric)
        graph.hnsw.efConstruction = params.ef_construction
        index = graph
    else:
        index = faiss.IndexIVFFlat(_flat_index(dim, metric), dim, params.nlist, faiss_metric)

    train_seconds: float | None = None
    if isinstance(params, IvfParams):
        start = time.perf_counter()
        index.train(base)
        train_seconds = time.perf_counter() - start
    if not index.is_trained:
        raise RuntimeError(f"{type(index).__name__} is not trained")
    start = time.perf_counter()
    index.add(base)
    add_seconds = time.perf_counter() - start
    return BuiltIndex(index=index, add_seconds=add_seconds, train_seconds=train_seconds)


def _hnsw_parameters(k: int, ef_search: int | None) -> faiss.SearchParameters:
    if ef_search is None:
        raise ValueError("ef_search is required for an HNSW index")
    if ef_search < k:
        raise ValueError(f"ef_search must be >= k ({k}), got {ef_search}")
    params = faiss.SearchParametersHNSW()
    params.efSearch = ef_search
    return params


def _ivf_parameters(nlist: int, nprobe: int | None) -> faiss.SearchParameters:
    if nprobe is None:
        raise ValueError("nprobe is required for an IVF index")
    if not 1 <= nprobe <= nlist:
        raise ValueError(f"nprobe must be between 1 and nlist ({nlist}), got {nprobe}")
    params = faiss.SearchParametersIVF()
    params.nprobe = nprobe
    return params


def make_searcher(
    index: faiss.Index, *, k: int, ef_search: int | None = None, nprobe: int | None = None
) -> Searcher:
    """Validate search parameters once and return a function that runs the search.

    Validation happens here, outside any timed loop, so a benchmark that times the returned
    function measures the FAISS call. HNSW needs ``ef_search >= k``: FAISS 1.16 returns
    missing (-1) ids when ``ef_search < k``. IVF needs ``1 <= nprobe <= nlist``: FAISS would
    silently search ``nlist`` lists for a larger ``nprobe``.
    """
    if not 1 <= k <= index.ntotal:
        raise ValueError(f"k must be between 1 and the index size {index.ntotal}, got {k}")
    if ef_search is not None and not isinstance(index, faiss.IndexHNSW):
        raise ValueError("ef_search applies only to HNSW indexes")
    if nprobe is not None and not isinstance(index, faiss.IndexIVF):
        raise ValueError("nprobe applies only to IVF indexes")
    params: faiss.SearchParameters | None = None
    if isinstance(index, faiss.IndexHNSW):
        params = _hnsw_parameters(k, ef_search)
    elif isinstance(index, faiss.IndexIVF):
        params = _ivf_parameters(index.nlist, nprobe)
    dim = index.d

    def search(queries: Vectors) -> SearchResult:
        if queries.shape[1] != dim:
            raise ValueError(f"query dimension {queries.shape[1]} does not match index {dim}")
        distances, ids = index.search(queries, k, params=params)
        return SearchResult(distances=distances, ids=ids)

    return search


def mean_distance_computations(
    index: faiss.Index,
    queries: Vectors,
    *,
    k: int,
    ef_search: int | None = None,
    nprobe: int | None = None,
) -> float:
    """Mean number of distance computations per query for an HNSW or IVF search.

    HNSW: the distances the graph walk evaluates. IVF: the ``nlist`` query-to-centroid
    distances of the exact coarse quantizer (built by ``build_index``), plus the distances to
    every vector in the probed lists.

    Reads FAISS's process-wide counters, so it must not run concurrently with other searches.
    Use it in a separate, untimed pass.
    """
    search = make_searcher(index, k=k, ef_search=ef_search, nprobe=nprobe)
    # The FAISS 1.16 stubs omit cvar.hnsw_stats and cvar.indexIVF_stats (they declare
    # hnsw_stats on HNSW, where it does not exist at runtime), so read them through an
    # explicitly untyped reference.
    cvar: Any = faiss.cvar
    if isinstance(index, faiss.IndexHNSW):
        hnsw_stats: faiss.HNSWStats = cvar.hnsw_stats
        before = hnsw_stats.ndis
        search(queries)
        return (hnsw_stats.ndis - before) / len(queries)
    if isinstance(index, faiss.IndexIVF):
        ivf_stats: faiss.IndexIVFStats = cvar.indexIVF_stats
        before = ivf_stats.ndis
        search(queries)
        return index.nlist + (ivf_stats.ndis - before) / len(queries)
    raise ValueError("distance computations are counted for HNSW and IVF indexes only")
