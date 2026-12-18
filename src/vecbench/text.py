"""Words and numbers shared by the charts and the README block of a benchmark result."""

from vecbench.results import BenchmarkResult, SearchCase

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
