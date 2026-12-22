"""Words and numbers shared by the charts, the README block and the advice of a benchmark result."""

from collections.abc import Callable

from vecbench.results import BenchmarkResult, Measured, SearchCase

TIMES = "\N{MULTIPLICATION SIGN}"
DASH = "\N{EN DASH}"


def flat_case(result: BenchmarkResult) -> SearchCase:
    """The one search case of the exact (Flat) index: the ground truth and the baseline."""
    return next(i for i in result.indexes if i.kind == "flat").searches[0]


def search_setting_label(case: SearchCase) -> str:
    """The search parameter of one case: ``efSearch 64``, ``nprobe 8``, or a dash for Flat."""
    if case.ef_search is not None:
        return f"efSearch {case.ef_search}"
    if case.nprobe is not None:
        return f"nprobe {case.nprobe}"
    return DASH


def format_seconds(value: float) -> str:
    """Three decimals below one second, one decimal from one second on."""
    return f"{value:.3f}" if value < 1 else f"{value:.1f}"


def num(value: float) -> str:
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def ranged(m: Measured, fmt: Callable[[float], str] = num) -> str:
    return f"{fmt(m.median)} ({fmt(m.min)}{DASH}{fmt(m.max)})"


def ratio(r: float) -> str:
    return f"{r:.1f}{TIMES}" if r < 10 else f"{r:,.0f}{TIMES}"


def versus(value: Measured, other: Measured) -> str:
    """How ``value`` compares with ``other``; overlapping run-to-run ranges are no difference."""
    if value.max >= other.min and value.min <= other.max:
        return "no measurable difference: the run-to-run ranges overlap"
    if value.median < other.median:
        return f"{ratio(other.median / value.median)} lower; the ranges do not overlap"
    return f"{ratio(value.median / other.median)} higher; the ranges do not overlap"
