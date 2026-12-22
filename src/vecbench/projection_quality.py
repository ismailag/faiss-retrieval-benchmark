"""How well a 2-D or 3-D map keeps the neighbourhoods of the vectors it draws.

Both spaces hold the same population: row ``i`` of ``points`` is where row ``i`` of ``vectors``
is drawn. For each query row, its own row is left out of both searches, and only it: a repeated
vector is a neighbour like any other. The ground truth is exact FAISS search, independent of the
approximate indexes the playground compares: cosine similarity (``IndexFlatIP`` on the
normalized vectors, as the playground searches them) in the vectors' space, Euclidean distance
(``IndexFlatL2``) on the map. A rank is a row's place among the ``N - 1`` other rows, nearest
first, starting at 1.

For each ``k``, over ``Q`` query rows of ``N``:

- **Neighbourhood recall@k**: ``|N_vectors(q, k) ∩ N_map(q, k)| / k``, averaged over the queries.
  The share of a vector's true neighbours that are also among its nearest dots.
- **Trustworthiness@k** (Venna and Kaski, 2001): ``1 - 2 / (Q k (2N - 3k - 1))`` times the sum,
  over each query's ``k`` nearest dots that are not among its ``k`` true neighbours, of
  ``rank in the vectors' space - k``. 1 when no dot near on the map is far in truth.
- **Continuity@k**: the same with the spaces swapped. 1 when no true neighbour is drawn far.

The normalization holds for ``k < N / 2``; larger ``k`` are skipped. Ranks are computed for a
batch of queries at a time, so memory stays near ``batch_bytes`` whatever ``N`` is; no ``N x N``
matrix is built.

``preservation`` measures recall per vector instead of on average: how many of each vector's true
neighbours the map keeps, at every ``k`` up to a limit. It ranks only the ``k_max`` nearest rows of
each space, so it is cheap enough to run over every vector.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from vecbench.search import Vectors

QUALITY_KS = (5, 10, 20, 50)
RANK_BATCH_BYTES = 64 * 2**20
"""Memory the ranks of one batch of queries may take."""
_BYTES_PER_RANKED_ROW = 40
"""Per query and per row, at the peak: FAISS ids (8) and distances (4), the ids without the
query (8), the two rank arrays (4 each), and the boolean masks."""
_PRESERVATION_BATCH = 256
"""Rows searched at a time by ``preservation``: 5 MB of ranks for 10,000 vectors."""


@dataclass(frozen=True)
class KQuality:
    k: int
    recall: float
    trustworthiness: float
    continuity: float


@dataclass(frozen=True)
class ProjectionQuality:
    n_points: int
    """``N``: the rows of both spaces."""
    n_queries: int
    """``Q``: the first rows, each searched among all ``N``."""
    by_k: tuple[KQuality, ...]
    skipped_ks: tuple[int, ...]
    """Requested ``k`` that are at least ``N / 2``."""


@dataclass(frozen=True)
class Preservation:
    """Every vector's neighbourhood in both spaces, and how much of it the map keeps."""

    near_in_space: NDArray[np.int32]
    """Row ``i``: the ``k_max`` nearest other rows of vector ``i``, nearest first."""
    near_on_map: NDArray[np.int32]
    """Row ``i``: the ``k_max`` nearest other dots of dot ``i``, nearest first."""
    kept: NDArray[np.uint8]
    """``kept[i, k - 1]``: how many of the ``k`` nearest of both lists are the same rows."""

    @property
    def k_max(self) -> int:
        return int(self.kept.shape[1])

    def mean_recall(self) -> NDArray[np.float64]:
        """Neighbourhood recall@k over every vector, for ``k`` from 1 to ``k_max``."""
        mean: NDArray[np.float64] = self.kept.mean(axis=0) / np.arange(1, self.k_max + 1)
        return mean


@dataclass(frozen=True)
class Neighbourhood:
    """One vector's ``k_max`` nearest rows in each space, with their ranks in the other one."""

    space_ids: NDArray[np.int32]
    space_similarities: NDArray[np.float64]
    space_map_ranks: NDArray[np.int32]
    """Where each of ``space_ids`` comes among the dots, nearest first from 1."""
    map_ids: NDArray[np.int32]
    map_similarities: NDArray[np.float64]
    map_space_ranks: NDArray[np.int32]
    """Where each of ``map_ids`` comes among the vectors, nearest first from 1."""


def evaluate(
    vectors: Vectors,
    points: NDArray[Any],
    *,
    ks: Sequence[int] = QUALITY_KS,
    n_queries: int | None = None,
    batch_bytes: int = RANK_BATCH_BYTES,
) -> ProjectionQuality:
    """The quality of a map at each ``k``, over its first ``n_queries`` rows (all by default).

    ``vectors`` are the normalized vectors; ``points[i]`` is where ``vectors[i]`` is drawn.
    """
    n = len(vectors)
    on_map = _check_points(points, n)
    queries = n if n_queries is None else n_queries
    if not 1 <= queries <= n:
        raise ValueError(f"n_queries must be between 1 and {n}, got {queries}")
    if any(k < 1 for k in ks):
        raise ValueError(f"every k must be at least 1, got {list(ks)}")
    kept = tuple(k for k in ks if 2 * k < n)
    skipped = tuple(k for k in ks if k not in kept)
    space, plane = faiss.IndexFlatIP(vectors.shape[1]), faiss.IndexFlatL2(on_map.shape[1])
    space.add(vectors)
    plane.add(on_map)

    batch = max(1, batch_bytes // (_BYTES_PER_RANKED_ROW * n))
    # Per k: shared neighbours, trustworthiness penalty, continuity penalty. Integers, so the
    # sums do not depend on the batch size.
    sums = {k: [0, 0, 0] for k in kept}
    for start in range(0, queries if kept else 0, batch):
        ids = np.arange(start, min(start + batch, queries))
        rank_x = _ranks(space, vectors[ids], ids, n)
        rank_y = _ranks(plane, on_map[ids], ids, n)
        for k in kept:
            near_x, near_y = rank_x <= k, rank_y <= k
            total = sums[k]
            total[0] += int(np.count_nonzero(near_x & near_y))
            total[1] += int((rank_x[near_y & ~near_x] - k).sum(dtype=np.int64))
            total[2] += int((rank_y[near_x & ~near_y] - k).sum(dtype=np.int64))

    def quality(k: int) -> KQuality:
        shared, trust_penalty, continuity_penalty = sums[k]
        scale = 2.0 / (queries * k * (2 * n - 3 * k - 1))
        return KQuality(
            k=k,
            recall=shared / (queries * k),
            trustworthiness=1.0 - scale * trust_penalty,
            continuity=1.0 - scale * continuity_penalty,
        )

    return ProjectionQuality(
        n_points=n, n_queries=queries, by_k=tuple(quality(k) for k in kept), skipped_ks=skipped
    )


def preservation(vectors: Vectors, points: NDArray[Any], *, k_max: int) -> Preservation:
    """How many of each vector's ``k`` nearest neighbours the map keeps, for every ``k`` up to
    ``k_max``. Populations, metrics and the left-out row are those of ``evaluate``, so the mean
    over the vectors is its recall."""
    n = len(vectors)
    on_map = _check_points(points, n)
    if not 1 <= k_max <= min(n - 1, np.iinfo(np.uint8).max):
        raise ValueError(f"k_max must be between 1 and {min(n - 1, 255)}, got {k_max}")
    space, plane = faiss.IndexFlatIP(vectors.shape[1]), faiss.IndexFlatL2(on_map.shape[1])
    space.add(vectors)
    plane.add(on_map)

    near_in_space = np.empty((n, k_max), dtype=np.int32)
    near_on_map = np.empty((n, k_max), dtype=np.int32)
    kept = np.empty((n, k_max), dtype=np.uint8)
    for start in range(0, n, _PRESERVATION_BATCH):
        ids = np.arange(start, min(start + _PRESERVATION_BATCH, n))
        true, drawn = (
            _nearest(space, vectors[ids], ids, k_max),
            _nearest(plane, on_map[ids], ids, k_max),
        )
        near_in_space[ids], near_on_map[ids] = true, drawn
        rows = np.arange(len(ids))[:, None]
        places = np.arange(k_max, dtype=np.int32)
        place_on_map = np.full((len(ids), n), k_max, dtype=np.int32)
        place_on_map[rows, drawn] = places
        # A shared neighbour counts from the k at which both lists have reached it.
        reached = np.maximum(place_on_map[rows, true], places)
        shared = reached < k_max
        added = np.bincount((rows * k_max + reached)[shared], minlength=len(ids) * k_max)
        kept[ids] = added.reshape(len(ids), k_max).cumsum(axis=1)
    return Preservation(near_in_space=near_in_space, near_on_map=near_on_map, kept=kept)


def neighbourhood(
    vectors: Vectors, points: NDArray[Any], near: Preservation, row: int
) -> Neighbourhood:
    """Vector ``row``'s nearest rows in both spaces, from ``near``, each with its rank in the
    other space among all rows."""
    n = len(vectors)
    on_map = _check_points(points, n)
    if not 0 <= row < n:
        raise ValueError(f"row must be between 0 and {n - 1}, got {row}")
    ids = np.array([row])

    def ranks(data: NDArray[np.float32], index: faiss.Index, listed: NDArray[np.int32]) -> Any:
        index.add(data)
        rank = _ranks(index, data[ids], ids, n)[0]
        # Ties may come in another order in a full search: the lists of ``near`` decide up to
        # k_max, so the ranks always agree with ``near.kept``.
        rank = np.maximum(rank, near.k_max + 1)
        rank[listed] = np.arange(1, near.k_max + 1)
        return rank

    true, drawn = near.near_in_space[row], near.near_on_map[row]
    rank_in_space = ranks(vectors, faiss.IndexFlatIP(vectors.shape[1]), true)
    rank_on_map = ranks(on_map, faiss.IndexFlatL2(on_map.shape[1]), drawn)
    similarity = np.asarray(vectors, dtype=np.float64) @ np.asarray(vectors[row], dtype=np.float64)
    return Neighbourhood(
        space_ids=true,
        space_similarities=similarity[true],
        space_map_ranks=rank_on_map[true],
        map_ids=drawn,
        map_similarities=similarity[drawn],
        map_space_ranks=rank_in_space[drawn],
    )


def map_recall(exact_ids: Sequence[int], points: NDArray[Any], spot: Sequence[float]) -> float:
    """One query's recall on the map: the share of its ``k`` true neighbours (``exact_ids``, ids
    into ``points``) that are among the ``k`` dots nearest to ``spot``, where it is drawn.

    The query is not one of the dots, so nothing is left out.
    """
    k = len(exact_ids)
    if k == 0:
        raise ValueError("map recall needs at least one true neighbour")
    squared = np.sum((np.asarray(points, dtype=np.float64) - np.asarray(spot)) ** 2, axis=1)
    nearest = np.argsort(squared, kind="stable")[:k]
    return len(set(exact_ids) & {int(i) for i in nearest}) / k


def _check_points(points: NDArray[Any], n: int) -> NDArray[np.float32]:
    if points.ndim != 2:
        raise ValueError(f"points must be a 2-D array, got shape {points.shape}")
    if len(points) != n:
        raise ValueError(f"points has {len(points)} rows; the vectors have {n}")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    return np.ascontiguousarray(points, dtype=np.float32)


def _nearest(index: faiss.Index, rows: NDArray[np.float32], ids: NDArray[Any], k: int) -> Any:
    """Each row's ``k`` nearest other rows of ``index``, nearest first."""
    found = index.search(rows, k + 1)[1]
    own = found == ids[:, None]
    # More than k rows equal to this one can push it out of its own results: every result is
    # then another row, and the last one is one too many.
    own[~own.any(axis=1), -1] = True
    return found[~own].reshape(len(ids), k)


def _ranks(index: faiss.Index, rows: NDArray[np.float32], ids: NDArray[Any], n: int) -> Any:
    """Each row's rank of every row of ``index``, nearest first from 1; its own row gets ``n``."""
    _, order = index.search(rows, n)
    own = order == ids[:, None]
    if not (own.sum(axis=1) == 1).all():
        raise RuntimeError("exact search did not return every row exactly once")
    others = order[~own].reshape(len(ids), n - 1)
    ranks = np.empty((len(ids), n), dtype=np.int32)
    ranks[np.arange(len(ids))[:, None], others] = np.arange(1, n, dtype=np.int32)
    ranks[np.arange(len(ids)), ids] = n
    return ranks
