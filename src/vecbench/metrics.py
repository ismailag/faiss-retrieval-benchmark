"""Retrieval quality and timing statistics."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


def recall_at_k(approx_ids: NDArray[np.int64], exact_ids: NDArray[np.int64], *, k: int) -> float:
    """Mean over queries of |approx top-k ∩ exact top-k| / k.

    Ids are compared as sets, so order inside the top k does not matter. A missing result
    (FAISS id -1) never matches, so it counts as a miss.
    """
    if approx_ids.ndim != 2 or exact_ids.ndim != 2:
        raise ValueError("id arrays must be 2-D (queries x results)")
    if approx_ids.shape[0] != exact_ids.shape[0]:
        raise ValueError(
            f"id arrays must have the same number of rows, got "
            f"{approx_ids.shape[0]} and {exact_ids.shape[0]}"
        )
    if not 1 <= k <= min(approx_ids.shape[1], exact_ids.shape[1]):
        raise ValueError(f"k must be between 1 and the number of result columns, got {k}")
    hits = [np.intersect1d(a[:k], e[:k]).size for a, e in zip(approx_ids, exact_ids, strict=True)]
    return float(np.mean(hits)) / k


@dataclass(frozen=True)
class LatencyStats:
    """Per-run latency statistics, in the unit of the input samples."""

    mean: float
    p50: float
    p95: float
    p99: float


def latency_stats(samples: NDArray[Any]) -> LatencyStats:
    """Mean and percentiles of per-query latencies (NumPy's linear interpolation method)."""
    _check_values(samples)
    if (samples < 0).any():
        raise ValueError("latency samples must not be negative")
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return LatencyStats(mean=float(samples.mean()), p50=float(p50), p95=float(p95), p99=float(p99))


@dataclass(frozen=True)
class Summary:
    """Median and range of one metric across repeated runs."""

    median: float
    min: float
    max: float


def summarize(values: Sequence[float]) -> Summary:
    """Summarize repeated runs of one metric as median, minimum and maximum."""
    array = np.asarray(values, dtype=np.float64)
    _check_values(array)
    return Summary(median=float(np.median(array)), min=float(array.min()), max=float(array.max()))


def _check_values(values: NDArray[Any]) -> None:
    if values.size == 0:
        raise ValueError("values must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
