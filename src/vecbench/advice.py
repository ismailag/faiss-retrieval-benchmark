"""Which index and parameters to use, read from a benchmark result."""

from vecbench.results import ApproxKind, BenchmarkResult, IndexResult, SearchCase


def fastest_setting(
    result: BenchmarkResult, target_recall: float, *kinds: ApproxKind
) -> tuple[IndexResult, SearchCase] | None:
    """The case of these index families with the lowest median p50 latency at the recall target."""
    candidates = [
        (index, case)
        for index in result.indexes
        if index.kind in kinds
        for case in index.searches
        if case.recall_at_k.median >= target_recall
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda ic: ic[1].latency_us.p50.median)
