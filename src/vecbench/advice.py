"""Which index and parameters to use, read from a benchmark result.

The advice measures nothing itself: ``vecbench advise`` runs the benchmark with a sweep sized to
the dataset (``bench.sweep_for``) and passes its result here. The rules treat overlapping
run-to-run ranges as no difference, as the report does.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from vecbench.results import (
    ApproxKind,
    BenchmarkResult,
    IndexKind,
    IndexResult,
    Measured,
    SearchCase,
)
from vecbench.search import HnswParams, IvfParams
from vecbench.text import flat_case, format_seconds, ranged, search_setting_label, versus

EXACT_IS_FAST_ENOUGH_US = 10_000.0
"""At or below this p50 latency, exact search is the best index overall: it misses nothing, and
making a question's vector with BGE-M3 on the same CPU already takes longer (about 45 ms)."""

DEFAULT_TARGET_RECALL = 0.95
ADVICE_FOLDER = ".advice"
"""Folder for the advisor's results inside the data folder. Dataset names cannot start with a
dot, so it never collides with a stored dataset."""

Found = tuple[IndexResult, SearchCase]


def advice_path(data_dir: Path, dataset: str) -> Path:
    """The benchmark result behind the advice for one stored dataset."""
    return data_dir / ADVICE_FOLDER / f"{dataset}.json"


class Setting(BaseModel):
    """One measured index with its search parameter."""

    label: str = Field(description="The index, its build and its search parameter, in words.")
    kind: IndexKind
    hnsw: HnswParams | None
    ivf: IvfParams | None
    ef_search: int | None
    nprobe: int | None
    recall_at_k: Measured
    p50_us: Measured = Field(description="Median latency of one query on one thread.")
    size_bytes: float
    build_seconds: float


class Advice(BaseModel):
    """The best fast index at a recall target, and whether exact search is the better choice."""

    target_recall: float
    k: int
    n_base: int
    n_queries: int = Field(description="Queries behind every recall and latency.")
    dim: int
    exact: Setting
    fast: Setting | None = Field(
        description="The best HNSW or IVF setting; null when none reached the target."
    )
    fast_reason: str
    best: Literal["exact", "fast"] = Field(description="The best index overall.")
    best_reason: str


def _reaching(result: BenchmarkResult, target_recall: float, *kinds: ApproxKind) -> list[Found]:
    return [
        (index, case)
        for index in result.indexes
        if index.kind in kinds
        for case in index.searches
        if case.recall_at_k.median >= target_recall
    ]


def _p50(found: Found) -> Measured:
    return found[1].latency_us.p50


def fastest_setting(
    result: BenchmarkResult, target_recall: float, *kinds: ApproxKind
) -> Found | None:
    """The case of these index families with the lowest median p50 latency at the recall target."""
    return min(_reaching(result, target_recall, *kinds), key=lambda f: _p50(f).median, default=None)


def advise(result: BenchmarkResult, target_recall: float) -> Advice:
    """The best fast index and the best index overall at a recall target.

    The best fast index is the HNSW or IVF setting with the lowest median p50 latency among
    those whose median recall reaches the target. That recall is a mean over the queries, so a
    single query can fall below it. Settings whose latency range overlaps with
    that one are as fast: the smallest index among them wins, then the shortest build. Overall,
    exact search wins while its p50 latency is at most ``EXACT_IS_FAST_ENOUGH_US``, and when no
    fast index reaches the target or is measurably faster.
    """
    flat = next(index for index in result.indexes if index.kind == "flat")
    exact = _setting(flat, flat_case(result))
    fastest = fastest_setting(result, target_recall, "hnsw", "ivf")
    if fastest is None:
        fast = None
        fast_reason = (
            f"No HNSW or IVF setting of this sweep reached recall@{result.config.k} "
            f"{target_recall:g}."
        )
    else:
        as_fast = [
            found
            for found in _reaching(result, target_recall, "hnsw", "ivf")
            if _p50(found).overlaps(_p50(fastest))
        ]
        chosen = min(
            as_fast,
            key=lambda f: (
                f[0].size_bytes.median,
                f[0].build_seconds.median,
                _p50(f).median,
            ),
        )
        fast = _setting(*chosen)
        fast_reason = _fast_reason(result, target_recall, chosen, others=len(as_fast) - 1)
    best, best_reason = _best(exact, fast)
    return Advice(
        target_recall=target_recall,
        k=result.config.k,
        n_base=result.dataset.n_base,
        n_queries=result.dataset.n_queries,
        dim=result.dataset.dim,
        exact=exact,
        fast=fast,
        fast_reason=fast_reason,
        best=best,
        best_reason=best_reason,
    )


def _setting(index: IndexResult, case: SearchCase) -> Setting:
    return Setting(
        label=index.label
        if index.kind == "flat"
        else f"{index.label}, {search_setting_label(case)}",
        kind=index.kind,
        hnsw=index.hnsw,
        ivf=index.ivf,
        ef_search=case.ef_search,
        nprobe=case.nprobe,
        recall_at_k=case.recall_at_k,
        p50_us=case.latency_us.p50,
        size_bytes=index.size_bytes.median,
        build_seconds=index.build_seconds.median,
    )


def _fast_reason(
    result: BenchmarkResult, target_recall: float, chosen: Found, *, others: int
) -> str:
    index, case = chosen
    p50, exact_p50 = case.latency_us.p50, flat_case(result).latency_us.p50
    parts = [
        f"recall@{result.config.k} {case.recall_at_k.median:.3f} on average over "
        f"{result.dataset.n_queries:,} queries (target {target_recall:g}).",
        f"p50 latency {ranged(p50)} µs against {ranged(exact_p50)} µs for exact search: "
        f"{versus(p50, exact_p50)}.",
    ]
    if case.distance_computations_per_query is not None:
        parts.append(
            f"It computes {case.distance_computations_per_query.median:,.0f} distances per query "
            f"instead of {result.dataset.n_base:,}."
        )
    parts.append(
        f"The index takes {index.size_bytes.median / 1e6:,.1f} MB and "
        f"{format_seconds(index.build_seconds.median)} s to build."
    )
    if others:
        parts.append(
            f"{others} other setting{'s are' if others > 1 else ' is'} as fast within the "
            "run-to-run range; this one has the smallest index, then the shortest build."
        )
    return " ".join(parts)


def _best(exact: Setting, fast: Setting | None) -> tuple[Literal["exact", "fast"], str]:
    p50_ms = exact.p50_us.median / 1e3
    exact_ms = f"{p50_ms:,.1f} ms" if p50_ms >= 0.1 else "less than 0.1 ms"
    limit = f"{EXACT_IS_FAST_ENOUGH_US / 1e3:.0f} ms"
    if exact.p50_us.median <= EXACT_IS_FAST_ENOUGH_US:
        return "exact", (
            f"Exact search misses nothing and answers in {exact_ms} (p50), within the {limit} "
            "this advice accepts. A faster index would only add misses."
        )
    if fast is None:
        return "exact", (
            f"Exact search takes {exact_ms} (p50), but no fast index reached the target."
        )
    if fast.p50_us.overlaps(exact.p50_us) or fast.p50_us.median > exact.p50_us.median:
        return "exact", (
            f"Exact search takes {exact_ms} (p50), but the best fast index is not measurably "
            "faster."
        )
    return "fast", (
        f"Exact search takes {exact_ms} (p50), more than the {limit} this advice accepts; the "
        f"fast index takes {fast.p50_us.median / 1e3:,.1f} ms."
    )
