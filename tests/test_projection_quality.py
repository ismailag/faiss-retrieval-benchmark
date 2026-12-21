from typing import Any

import numpy as np
import pytest

from vecbench.projection_quality import KQuality, evaluate, map_recall
from vecbench.search import Metric, Vectors, prepare

Array = np.ndarray[Any, Any]


def unit_rows(n: int, dim: int, seed: int) -> Vectors:
    return prepare(np.random.default_rng(seed).normal(size=(n, dim)), Metric.COSINE)


def lossy_map(x: Vectors, dim: int = 2, seed: int = 1) -> Array:
    """A random linear map of ``x`` to ``dim`` coordinates: it keeps some neighbourhoods."""
    weights = np.random.default_rng(seed).normal(size=(x.shape[1], dim))
    return np.asarray(x, dtype=np.float64) @ weights


def reference(x: Vectors, y: Array, k: int, n_queries: int) -> KQuality:
    """Brute force with full matrices: ranks among the other rows, cosine in ``x``, L2 in ``y``."""
    n = len(x)
    sim = np.asarray(x, dtype=np.float64) @ np.asarray(x, dtype=np.float64).T
    np.fill_diagonal(sim, -np.inf)
    dist = ((y[:, None, :] - y[None, :, :]) ** 2).sum(axis=-1)
    np.fill_diagonal(dist, np.inf)
    rows = np.arange(n)[:, None]
    rank_x = np.empty((n, n), dtype=np.int64)
    rank_y = np.empty((n, n), dtype=np.int64)
    rank_x[rows, np.argsort(-sim, axis=1, kind="stable")] = np.arange(1, n + 1)
    rank_y[rows, np.argsort(dist, axis=1, kind="stable")] = np.arange(1, n + 1)
    rank_x, rank_y = rank_x[:n_queries], rank_y[:n_queries]
    near_x, near_y = rank_x <= k, rank_y <= k
    scale = 2.0 / (n_queries * k * (2 * n - 3 * k - 1))
    return KQuality(
        k=k,
        recall=float((near_x & near_y).sum() / (n_queries * k)),
        trustworthiness=1.0 - scale * float(((rank_x - k) * (near_y & ~near_x)).sum()),
        continuity=1.0 - scale * float(((rank_y - k) * (near_x & ~near_y)).sum()),
    )


def test_a_map_that_keeps_every_distance_order_scores_one() -> None:
    x = unit_rows(150, 3, seed=2)

    quality = evaluate(x, np.asarray(x, dtype=np.float64), ks=(5, 10, 20, 50))

    assert [q.k for q in quality.by_k] == [5, 10, 20, 50]
    for q in quality.by_k:
        assert (q.recall, q.trustworthiness, q.continuity) == pytest.approx((1.0, 1.0, 1.0))


def test_quality_matches_brute_force_on_every_query() -> None:
    x = unit_rows(200, 8, seed=3)
    y = lossy_map(x)

    quality = evaluate(x, y, ks=(5, 10, 20, 50))

    assert quality.n_points == 200
    assert quality.n_queries == 200
    for q in quality.by_k:
        expected = reference(x, y, q.k, 200)
        assert q.recall == pytest.approx(expected.recall)
        assert q.trustworthiness == pytest.approx(expected.trustworthiness)
        assert q.continuity == pytest.approx(expected.continuity)
    # A lossy map loses something: the reference is not trivially 1.
    assert quality.by_k[0].recall < 0.9


def test_quality_over_the_first_queries_matches_brute_force_on_those_rows() -> None:
    x = unit_rows(200, 8, seed=4)
    y = lossy_map(x, dim=3)

    quality = evaluate(x, y, ks=(10,), n_queries=40)

    expected = reference(x, y, 10, 40)
    assert quality.n_queries == 40
    assert quality.by_k[0].recall == pytest.approx(expected.recall)
    assert quality.by_k[0].trustworthiness == pytest.approx(expected.trustworthiness)
    assert quality.by_k[0].continuity == pytest.approx(expected.continuity)


def test_small_batches_give_the_same_quality_as_one_batch() -> None:
    x = unit_rows(120, 8, seed=5)
    y = lossy_map(x)

    whole = evaluate(x, y, ks=(5, 20))
    one_row_at_a_time = evaluate(x, y, ks=(5, 20), batch_bytes=1)

    assert one_row_at_a_time == whole


def test_quality_skips_k_at_or_above_half_the_points() -> None:
    x = unit_rows(60, 4, seed=6)

    quality = evaluate(x, lossy_map(x), ks=(5, 10, 20, 50))

    assert [q.k for q in quality.by_k] == [5, 10, 20]
    assert quality.skipped_ks == (50,)


def test_only_the_query_itself_is_left_out_when_rows_repeat() -> None:
    # Every row twice: a row's nearest other row is its twin, at similarity 1.
    x = prepare(np.repeat(np.asarray(unit_rows(40, 6, seed=7)), 2, axis=0), Metric.COSINE)
    y = np.asarray(x, dtype=np.float64)
    twins_apart = y.copy()
    twins_apart[1::2] += 100.0  # every second twin far away from the first

    assert evaluate(x, y, ks=(1,)).by_k[0].recall == 1.0
    assert evaluate(x, twins_apart, ks=(1,)).by_k[0].recall == 0.0


@pytest.mark.parametrize(
    ("points", "n_queries", "message"),
    [
        (np.zeros((50, 2)), None, "rows"),
        (np.full((60, 2), np.nan), None, "finite"),
        (np.zeros(60), None, "2-D"),
        (np.zeros((60, 2)), 0, "n_queries"),
        (np.zeros((60, 2)), 61, "n_queries"),
    ],
)
def test_bad_input_is_rejected(points: Array, n_queries: int | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate(unit_rows(60, 4, seed=8), points, ks=(5,), n_queries=n_queries)


def test_a_k_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        evaluate(unit_rows(60, 4, seed=8), np.zeros((60, 2)), ks=(0, 5))


def test_map_recall_is_the_share_of_true_neighbours_among_the_dots_nearest_the_spot() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, -4.0]])

    # The 3 dots nearest (0.1, 0) are 0, 1 and 2; two of the 3 true neighbours are among them.
    assert map_recall([2, 3, 0], points, (0.1, 0.0)) == pytest.approx(2 / 3)
    assert map_recall([0, 1], points, (0.1, 0.0)) == 1.0
    assert map_recall([4], points, (0.1, 0.0)) == 0.0


def test_map_recall_needs_true_neighbours() -> None:
    with pytest.raises(ValueError, match="at least one"):
        map_recall([], np.zeros((3, 2)), (0.0, 0.0))
