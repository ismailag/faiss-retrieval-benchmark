"""The README results block, generated from a benchmark result, with its charts.

Every number in the block comes from the result file, so the README never holds hand-copied
numbers. The charts are drawn by ``vecbench.charts``.
"""

import os
from collections.abc import Callable
from pathlib import Path

from vecbench.charts import (
    DASH,
    TIMES,
    flat_case,
    format_seconds,
    search_setting_label,
    write_charts,
)
from vecbench.files import write_atomically
from vecbench.results import (
    TIE_TOLERANCE,
    BenchmarkResult,
    IndexKind,
    IndexResult,
    Measured,
    SearchCase,
)

RECALL_TARGET = 0.95
FAMILIES: tuple[tuple[IndexKind, str], ...] = (("hnsw", "HNSW"), ("ivf", "IVF"))


def block_markers(preset: str) -> tuple[str, str]:
    """The README markers around the results block of one preset."""
    return f"<!-- results:{preset}:start -->", f"<!-- results:{preset}:end -->"


def render_report(result: BenchmarkResult, *, charts_dir: Path, readme: Path) -> list[Path]:
    """Write light and dark SVG charts and replace the README block of the result's preset.

    Each preset has its own block, so publishing one result leaves the others untouched.
    """
    start, end = block_markers(result.config.preset)
    text = readme.read_text()
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) > text.index(end):
        raise ValueError(
            f"{readme.name} must contain the results markers {start} and {end} "
            "exactly once, in that order"
        )

    written = write_charts(result, charts_dir)
    charts_rel = Path(os.path.relpath(charts_dir, readme.parent)).as_posix()
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    new_text = before + _block(result, charts_rel) + after
    write_atomically(readme, lambda tmp: tmp.write_text(new_text))
    written.append(readme)
    return written


# --- block ----------------------------------------------------------------------------


def _num(value: float) -> str:
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def _ranged(m: Measured, fmt: Callable[[float], str] = _num) -> str:
    return f"{fmt(m.median)} ({fmt(m.min)}{DASH}{fmt(m.max)})"


def _ratio(r: float) -> str:
    return f"{r:.1f}{TIMES}" if r < 10 else f"{r:,.0f}{TIMES}"


def _fastest(result: BenchmarkResult, kind: IndexKind) -> tuple[IndexResult, SearchCase] | None:
    """The case of one index family with the lowest median p50 latency at the recall target."""
    candidates = [
        (index, case)
        for index in result.indexes
        if index.kind == kind
        for case in index.searches
        if case.recall_at_k.median >= RECALL_TARGET
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda ic: ic[1].latency_us.p50.median)


def _versus(value: Measured, other: Measured) -> str:
    """How ``value`` compares with ``other``; overlapping run-to-run ranges are no difference."""
    if value.max >= other.min and value.min <= other.max:
        return "no measurable difference: the run-to-run ranges overlap"
    if value.median < other.median:
        return f"{_ratio(other.median / value.median)} lower; the ranges do not overlap"
    return f"{_ratio(value.median / other.median)} higher; the ranges do not overlap"


def _headline(result: BenchmarkResult) -> str:
    k, n_base = result.config.k, result.dataset.n_base
    flat = flat_case(result).latency_us.p50
    target = f"recall@{k} ≥ {RECALL_TARGET}"
    leads: dict[IndexKind, str] = {"hnsw": f"At {target}, the", "ivf": "At the same target, the"}
    paragraphs: list[str] = []
    fastest: dict[IndexKind, SearchCase] = {}
    for kind, name in FAMILIES:
        found = _fastest(result, kind)
        if found is None:
            paragraphs.append(f"No {name} setting reached {target} in this run.")
            continue
        index, case = found
        fastest[kind] = case
        p50 = case.latency_us.p50
        text = (
            f"**{leads[kind]} fastest {name} setting is {index.label}, "
            f"{search_setting_label(case)}:** "
            f"recall@{k} {case.recall_at_k.median:.3f}, p50 latency {_num(p50.median)} µs "
            f"against {_num(flat.median)} µs for exact search ({_versus(p50, flat)})."
        )
        if case.distance_computations_per_query is not None:
            ndis = case.distance_computations_per_query.median
            text += (
                f" It computes {ndis:,.0f} distances per query instead of {n_base:,} "
                f"({_ratio(n_base / ndis)} fewer)."
            )
        paragraphs.append(text)
    if len(fastest) == len(FAMILIES):
        hnsw, ivf = fastest["hnsw"].latency_us.p50, fastest["ivf"].latency_us.p50
        paragraphs.append(
            "**HNSW against IVF**, each at its fastest setting above: p50 latency "
            f"{_num(hnsw.median)} µs against {_num(ivf.median)} µs ({_versus(hnsw, ivf)})."
        )
    return "\n\n".join(paragraphs)


def _batch_gain(case: SearchCase) -> float:
    """Batch QPS relative to the single-query rate (1 / mean latency)."""
    return case.qps.median * case.latency_us.mean.median * 1e-6


def _batch_gains(result: BenchmarkResult, kind: IndexKind) -> list[float]:
    return [_batch_gain(c) for i in result.indexes if i.kind == kind for c in i.searches]


def _gain_range(gains: list[float]) -> str:
    return f"{min(gains):.1f}{TIMES}{DASH}{max(gains):.1f}{TIMES}"


def _ns_per_distance(case: SearchCase, n_base: int) -> str:
    dist = case.distance_computations_per_query
    computed = n_base if dist is None else dist.median
    return f"{case.latency_us.p50.median * 1e3 / computed:,.0f} ns"


def _limiters(result: BenchmarkResult) -> str:
    flat = flat_case(result)
    n_base = result.dataset.n_base
    raw_mb = result.raw_vector_bytes / 1e6
    gb_per_s = result.raw_vector_bytes / (flat.latency_us.p50.median * 1e-6) / 1e9

    per_distance = [f"{_ns_per_distance(flat, n_base)} for exact search"]
    for kind, name in FAMILIES:
        found = _fastest(result, kind)
        if found is not None:
            per_distance.append(
                f"{_ns_per_distance(found[1], n_base)} for the fastest {name} setting"
            )
    *rest, last = per_distance
    listed = f"{', '.join(rest)} and {last}" if rest else last
    hnsw_gains, ivf_gains = _batch_gains(result, "hnsw"), _batch_gains(result, "ivf")
    exact_gain = f"{_batch_gain(flat):.1f}{TIMES} the single-query rate for exact search"
    others = f"{_gain_range(hnsw_gains)} for HNSW and {_gain_range(ivf_gains)} for IVF"
    one_call = f"one call with all {result.dataset.n_queries:,} queries gives"
    # Claim the contrast only when exact search gains more from batching than every
    # approximate case does.
    if _batch_gain(flat) > max(hnsw_gains + ivf_gains):
        batching = (
            f"Batching shows the difference: {one_call} {exact_gain}, because the matrix "
            f"multiply reuses each loaded vector across queries, but {others}."
        )
    else:
        batching = (
            f"Batching does not separate them on this data: {one_call} {exact_gain}, {others}."
        )
    return (
        f"**What limits each index.** Exact search reads all {raw_mb:.1f} MB of vectors for "
        f"every query; at the median single-query latency that is {gb_per_s:.1f} GB/s, "
        "consistent with a memory-bandwidth bound on one core. HNSW is bound by the distances "
        "it computes and the scattered memory reads behind them: its latency rises with the "
        "distance computations per query in the table. IVF compares the query with every "
        "centroid, then scans every vector in the nprobe nearest lists, which are stored "
        "contiguously; its latency also rises with the distance computations per query. Per "
        f"distance computed, the median p50 latency is {listed}. {batching}"
    )


def _empty_results(result: BenchmarkResult) -> str | None:
    """A sentence on every case that left result slots empty, or None if no case did."""
    slots = result.dataset.n_queries * result.config.k
    cases = [
        f"{index.label} at {search_setting_label(case)} left {case.missing_ids.median:,.0f} "
        f"of {slots:,} result slots empty "
        f"({case.missing_ids.min:,.0f}{DASH}{case.missing_ids.max:,.0f})"
        for index in result.indexes
        for case in index.searches
        if case.missing_ids.max > 0
    ]
    if not cases:
        return None
    return (
        f"**Empty results.** {'; '.join(cases)}: median and min{DASH}max over runs. The probed "
        "lists held fewer than k vectors in total; every empty slot counts as a miss in recall."
    )


def _picture(charts_rel: str, name: str, alt: str) -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="{charts_rel}/{name}-dark.svg">\n'
        f'  <img alt="{alt}" src="{charts_rel}/{name}-light.svg">\n'
        "</picture>"
    )


def _ties(result: BenchmarkResult) -> str | None:
    """A sentence on queries whose k-th true neighbor is ambiguous, or None if there are none."""
    if result.tied_queries == 0:
        return None
    k = result.config.k
    return (
        f"**Ties at rank {k}.** For {result.tied_queries:,} of {result.dataset.n_queries:,} "
        f"queries, the {k}th and {k + 1}th true neighbors have equal scores (within "
        f"{TIE_TOLERANCE:g}). An approximate search that returns the other one of the pair is "
        "counted as a miss, so recall can be slightly understated for these queries."
    )


def _dataset_sentence(result: BenchmarkResult) -> str:
    ds = result.dataset
    parts = [
        f"{ds.description}, {ds.n_base:,} vectors {TIMES} {ds.dim}-d, {ds.n_queries:,} queries"
    ]
    if ds.stored_n_base is not None and ds.n_base < ds.stored_n_base:
        parts.append(
            f"the {ds.n_base:,} base vectors are a seeded random sample of the "
            f"{ds.stored_n_base:,} stored"
        )
    if ds.stored_n_queries is not None and ds.n_queries < ds.stored_n_queries:
        parts.append(
            f"the {ds.n_queries:,} queries are a seeded random sample of the "
            f"{ds.stored_n_queries:,} stored"
        )
    if ds.url:
        parts.append(f"source {ds.url}")
    if ds.license:
        parts.append(f"license {ds.license}")
    if ds.sha256:
        parts.append(f"stored data SHA-256 `{ds.sha256[:12]}`")
    return "; ".join(parts)


def _setup(result: BenchmarkResult) -> str:
    c, env = result.config, result.environment
    commit = f"`{env.git_commit[:7]}`" if env.git_commit else "unknown"
    if env.git_dirty:
        commit += " (uncommitted changes present)"
    return (
        f"**Setup:** {_dataset_sentence(result)}; k={c.k}, cosine "
        f"similarity. {env.cpu_model}, {env.logical_cpus} logical CPUs, {env.os}. Python "
        f"{env.python}, FAISS {env.faiss}, NumPy {env.numpy}. Build threads {env.build_threads}, "
        f"batch-search threads {env.search_threads}, latency on {env.latency_threads} thread, "
        f"{env.cache} cache. {c.runs} runs per case in alternating order; values are medians "
        f"with min{DASH}max ranges. Code commit {commit}, run finished "
        f"{env.finished_at:%Y-%m-%d %H:%M} UTC."
    )


def _search_table(result: BenchmarkResult) -> list[str]:
    k, n_base = result.config.k, result.dataset.n_base
    lines = [
        f"| Index | Search setting | Recall@{k} | p50 µs | p95 µs | p99 µs | Mean µs "
        "| QPS (batch) | Distances / query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index in result.indexes:
        for case in index.searches:
            lat = case.latency_us
            dist = case.distance_computations_per_query
            computed = f"{n_base:,} (all)" if dist is None else _ranged(dist, lambda v: f"{v:,.0f}")
            lines.append(
                f"| {index.label} | {search_setting_label(case)} "
                f"| {_ranged(case.recall_at_k, lambda v: f'{v:.3f}')} | {_ranged(lat.p50)} "
                f"| {_ranged(lat.p95)} | {_ranged(lat.p99)} | {_ranged(lat.mean)} "
                f"| {_ranged(case.qps, lambda v: f'{v:,.0f}')} "
                f"| {computed} |"
            )
    return lines


def _build_table(result: BenchmarkResult) -> list[str]:
    lines = [
        "| Index | Training, s | Adding, s | Build total, s | Size, MB | Size / raw vectors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for index in result.indexes:
        lines.append(_build_row(index, result.raw_vector_bytes))
    return lines


def _build_row(index: IndexResult, raw_bytes: int) -> str:
    size = index.size_bytes.median
    training = (
        "not needed"
        if index.train_seconds is None
        else _ranged(index.train_seconds, format_seconds)
    )
    return (
        f"| {index.label} | {training} | {_ranged(index.add_seconds, format_seconds)} "
        f"| {_ranged(index.build_seconds, format_seconds)} | {size / 1e6:.1f} "
        f"| {size / raw_bytes:.2f}{TIMES} |"
    )


def _block(result: BenchmarkResult, charts_rel: str) -> str:
    k = result.config.k
    empty = _empty_results(result)
    ties = _ties(result)
    start, end = block_markers(result.config.preset)
    parts = [
        start,
        f"<!-- Generated by `vecbench report` from the `{result.config.preset}` benchmark result. "
        "Do not edit. -->",
        "",
        _headline(result),
        "",
        _picture(
            charts_rel,
            "recall_latency",
            f"Recall@{k} against p50 latency for each HNSW and IVF build and for exact search",
        ),
        "",
        _picture(charts_rel, "build_cost", "Build time and index size for each index"),
        "",
        _limiters(result),
        "",
        *([empty, ""] if empty else []),
        *([ties, ""] if ties else []),
        _setup(result),
        "",
        "<details>",
        "<summary>Full results: every index and search setting</summary>",
        "",
        *_search_table(result),
        "",
        *_build_table(result),
        "",
        "</details>",
        end,
    ]
    return "\n".join(parts)
