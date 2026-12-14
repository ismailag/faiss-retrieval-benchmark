import math

import numpy as np
import pytest

from vecbench.metrics import latency_stats, recall_at_k, summarize


def ids(rows: list[list[int]]) -> np.ndarray:
    return np.array(rows, dtype=np.int64)


def test_recall_identical_results_is_one() -> None:
    exact = ids([[1, 2, 3], [4, 5, 6]])

    assert recall_at_k(exact.copy(), exact, k=3) == 1.0


def test_recall_disjoint_results_is_zero() -> None:
    assert recall_at_k(ids([[7, 8, 9]]), ids([[1, 2, 3]]), k=3) == 0.0


def test_recall_is_mean_of_per_query_overlap() -> None:
    exact = ids([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    approx = ids([[1, 2, 3, 4, 99], [6, 7, 8, 98, 97]])

    assert recall_at_k(approx, exact, k=5) == pytest.approx(0.7)


def test_recall_ignores_order_within_top_k() -> None:
    assert recall_at_k(ids([[3, 2, 1]]), ids([[1, 2, 3]]), k=3) == 1.0


def test_recall_counts_missing_ids_as_misses() -> None:
    assert recall_at_k(ids([[1, 2, -1, -1]]), ids([[1, 2, 3, 4]]), k=4) == 0.5


def test_recall_uses_only_first_k_columns() -> None:
    exact = ids([[1, 2, 3, 4]])
    approx = ids([[1, 2, 4, 3]])

    assert recall_at_k(approx, exact, k=2) == 1.0
    assert recall_at_k(ids([[1, 9, 3, 2]]), exact, k=2) == 0.5


@pytest.mark.parametrize(
    ("approx", "exact", "k"),
    [
        (ids([[1, 2]]), ids([[1, 2], [3, 4]]), 2),
        (ids([[1, 2]]), ids([[1, 2]]), 3),
        (ids([[1, 2]]), ids([[1, 2]]), 0),
        (np.array([1, 2]), np.array([1, 2]), 2),
    ],
    ids=["row-count-mismatch", "k-above-columns", "k-zero", "one-dimensional"],
)
def test_recall_rejects_bad_shapes(approx: np.ndarray, exact: np.ndarray, k: int) -> None:
    with pytest.raises(ValueError, match=r"2-D|rows|k must be"):
        recall_at_k(approx, exact, k=k)


def test_latency_stats_literal() -> None:
    stats = latency_stats(np.arange(1, 101, dtype=np.float64))

    assert stats.mean == pytest.approx(50.5)
    assert stats.p50 == pytest.approx(50.5)
    assert stats.p95 == pytest.approx(95.05)
    assert stats.p99 == pytest.approx(99.01)


@pytest.mark.parametrize(
    "samples",
    [np.array([]), np.array([1.0, -1.0]), np.array([1.0, math.nan])],
    ids=["empty", "negative", "nan"],
)
def test_latency_stats_rejects_invalid_samples(samples: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"empty|negative|finite"):
        latency_stats(samples)


def test_summarize_literal() -> None:
    odd = summarize([3.0, 1.0, 2.0, 5.0, 4.0])
    even = summarize([4.0, 1.0, 3.0, 2.0])

    assert (odd.median, odd.min, odd.max) == (3.0, 1.0, 5.0)
    assert (even.median, even.min, even.max) == (2.5, 1.0, 4.0)


@pytest.mark.parametrize("values", [[], [1.0, math.inf]], ids=["empty", "inf"])
def test_summarize_rejects_invalid_values(values: list[float]) -> None:
    with pytest.raises(ValueError, match=r"empty|finite"):
        summarize(values)
