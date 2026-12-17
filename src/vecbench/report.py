"""Charts and the README results block, generated from a benchmark result.

Every number in the block comes from the result file, so the README never holds hand-copied
numbers. Each chart is drawn twice, for GitHub's light and dark themes. Colors come from a
palette checked for color-vision deficiency in both modes: hue encodes the HNSW ``M`` value
or IVF, and marker shape encodes ``efConstruction`` (HNSW) or ``nlist`` (IVF, dashed lines),
so no series is identified by color alone.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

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
TIMES = "\N{MULTIPLICATION SIGN}"
DASH = "\N{EN DASH}"
HNSW_MARKERS = ("o", "s")
"""One marker per HNSW efConstruction value."""
IVF_MARKERS = ("^", "v")
"""One marker per IVF nlist value. None of these is used for HNSW or for Flat ("D")."""
FAMILIES: tuple[tuple[IndexKind, str], ...] = (("hnsw", "HNSW"), ("ivf", "IVF"))


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    series: tuple[str, ...]
    """Hues in fixed order; the first three pass the all-pairs CVD checks in this mode."""


THEMES = (
    Theme(
        name="light",
        surface="#ffffff",
        ink="#191919",
        ink_secondary="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        series=("#257de0", "#f47230", "#00b894"),
    ),
    Theme(
        name="dark",
        surface="#191919",
        ink="#efefef",
        ink_secondary="#9c9c9c",
        grid="#303030",
        axis="#474747",
        series=("#338ced", "#e76624", "#00a888"),
    ),
)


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

    charts_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Callable[[BenchmarkResult, Theme], Figure]] = {
        "recall_latency": _recall_latency_figure,
        "build_cost": _build_cost_figure,
    }
    written: list[Path] = []
    with matplotlib.rc_context(
        {
            "svg.fonttype": "path",  # same rendering everywhere, no font lookup by the viewer
            "svg.hashsalt": "vecbench",  # stable element ids, so reruns give identical files
            "font.family": "DejaVu Sans",
            "font.size": 9,
        }
    ):
        for theme in THEMES:
            for name, draw in figures.items():
                path = charts_dir / f"{name}-{theme.name}.svg"
                write_atomically(path, partial(_save_svg, draw(result, theme)))
                written.append(path)

    charts_rel = Path(os.path.relpath(charts_dir, readme.parent)).as_posix()
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    new_text = before + _block(result, charts_rel) + after
    write_atomically(readme, lambda tmp: tmp.write_text(new_text))
    written.append(readme)
    return written


# --- charts ----------------------------------------------------------------------------------


def _save_svg(figure: Figure, path: Path) -> None:
    figure.savefig(path, format="svg", metadata={"Date": None})


def _footer(result: BenchmarkResult) -> str:
    ds, env = result.dataset, result.environment
    return (
        f"{ds.description}: {ds.n_base:,} vectors {TIMES} {ds.dim}-d, "
        f"{ds.n_queries:,} queries, k={result.config.k}, cosine similarity\n"
        f"{env.cpu_model}, latency on {env.latency_threads} thread · median of "
        f"{result.config.runs} runs, bars = min{DASH}max range"
    )


def _style(ax: Axes, theme: Theme) -> None:
    ax.set_facecolor(theme.surface)
    ax.grid(True, color=theme.grid, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(colors=theme.ink_secondary, length=0, labelsize=8.5)
    ax.xaxis.label.set_color(theme.ink_secondary)
    ax.yaxis.label.set_color(theme.ink_secondary)


TOP_IN, BOTTOM_IN = 0.85, 1.05  # inches reserved for titles and for axis label plus footer


def _figure(theme: Theme, height: float, title: str, subtitle: str, footer: str) -> Figure:
    fig = Figure(figsize=(8, height), facecolor=theme.surface)
    fig.text(0.02, 1 - 0.15 / height, title, color=theme.ink, fontsize=12, weight="bold", va="top")
    fig.text(0.02, 1 - 0.42 / height, subtitle, color=theme.ink_secondary, fontsize=9, va="top")
    fig.text(0.02, 0.08 / height, footer, color=theme.ink_secondary, fontsize=7.5, va="bottom")
    return fig


def _plot_area(height: float) -> tuple[float, float]:
    """Bottom and height of the axes, as figure fractions."""
    return BOTTOM_IN / height, (height - BOTTOM_IN - TOP_IN) / height


def _plain(value: float, _pos: int | None) -> str:
    return f"{value:,.0f}"


def _seconds(value: float) -> str:
    return f"{value:.3f}" if value < 1 else f"{value:.1f}"


def _error_bars(values: list[Measured], scale: float = 1.0) -> list[list[float]]:
    """Matplotlib's asymmetric error bars: the distance from each median to its min and max."""
    return [
        [(v.median - v.min) / scale for v in values],
        [(v.max - v.median) / scale for v in values],
    ]


def _point_style(theme: Theme) -> dict[str, Any]:
    """Marker and error-bar style shared by every plotted series."""
    return {
        "elinewidth": 1,
        "capsize": 0,
        "markersize": 6,
        "markeredgecolor": theme.surface,
        "markeredgewidth": 1.5,
    }


def _sweep(ax: Axes, index: IndexResult, theme: Theme, color: str, marker: str) -> None:
    """One line through the search settings of one build, with min-max error bars."""
    p50 = [c.latency_us.p50 for c in index.searches]
    recall = [c.recall_at_k for c in index.searches]
    ax.errorbar(
        [v.median for v in p50],
        [v.median for v in recall],
        xerr=_error_bars(p50),
        yerr=_error_bars(recall),
        color=color,
        marker=marker,
        linestyle="--" if index.kind == "ivf" else "-",
        linewidth=1.5,
        label=index.label,
        **_point_style(theme),
    )


def _label_low_end(ax: Axes, case: SearchCase, theme: Theme) -> None:
    ax.annotate(
        _setting(case),
        (case.latency_us.p50.median, case.recall_at_k.median),
        xytext=(6, -12),
        textcoords="offset points",
        ha="left",
        va="center",
        color=theme.ink_secondary,
        fontsize=8,
    )


def _recall_latency_figure(result: BenchmarkResult, theme: Theme) -> Figure:
    k = result.config.k
    hnsw = [(i, i.hnsw) for i in result.indexes if i.hnsw is not None]
    ivf = [(i, i.ivf) for i in result.indexes if i.ivf is not None]
    ms = sorted({p.m for _, p in hnsw})
    ef_cs = sorted({p.ef_construction for _, p in hnsw})
    nlists = sorted({p.nlist for _, p in ivf})
    # The last validated hue is reserved for IVF, so it keeps its color in every chart.
    if (
        len(ms) > len(theme.series) - 1
        or len(ef_cs) > len(HNSW_MARKERS)
        or len(nlists) > len(IVF_MARKERS)
    ):
        raise ValueError("too many index configurations to encode with the validated palette")

    height = 5.4
    fig = _figure(
        theme,
        height,
        f"Recall@{k} against single-query latency",
        "Each line is one index build; efSearch (HNSW) or nprobe (IVF, dashed) rises from left "
        "to right. Up and left is better.",
        _footer(result),
    )
    bottom, plot_height = _plot_area(height)
    ax = fig.add_axes((0.09, bottom, 0.88, plot_height))
    _style(ax, theme)

    for index, hnsw_params in hnsw:
        color = theme.series[ms.index(hnsw_params.m)]
        _sweep(ax, index, theme, color, HNSW_MARKERS[ef_cs.index(hnsw_params.ef_construction)])
    for index, ivf_params in ivf:
        _sweep(ax, index, theme, theme.series[-1], IVF_MARKERS[nlists.index(ivf_params.nlist)])

    # Label only the low end of one sweep per family: the high ends crowd together near 1.0.
    for family in ([i for i, _ in hnsw], [i for i, _ in ivf]):
        if family:
            _label_low_end(ax, family[0].searches[0], theme)

    flat = _flat_case(result)
    ax.errorbar(
        [flat.latency_us.p50.median],
        [flat.recall_at_k.median],
        xerr=_error_bars([flat.latency_us.p50]),
        color=theme.ink,
        marker="D",
        linestyle="none",
        label="Flat (exact)",
        **_point_style(theme),
    )
    ax.annotate(
        "Flat (exact)",
        (flat.latency_us.p50.median, flat.recall_at_k.median),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=theme.ink,
        fontsize=8,
    )

    lowest = max(0.0, min(c.recall_at_k.min for i in result.indexes for c in i.searches) - 0.04)
    ax.set_ylim(lowest, 1 + (1 - lowest) * 0.08)
    ax.set_yticks([t for t in ax.get_yticks() if lowest <= t <= 1.0])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("p50 latency per query (µs, log scale)")
    ax.set_ylabel(f"recall@{k}")
    legend = ax.legend(loc="lower right", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(theme.ink_secondary)
    return fig


def _build_cost_figure(result: BenchmarkResult, theme: Theme) -> Figure:
    labels = [i.label for i in result.indexes]
    rows = range(len(labels))
    height = BOTTOM_IN + TOP_IN + 0.45 * len(labels) + 0.3
    fig = _figure(
        theme,
        height,
        "Build cost",
        "HNSW pays with graph construction time and memory for its links; IVF with k-means "
        "training and an 8-byte id per vector.",
        _footer(result),
    )
    bottom, plot_height = _plot_area(height)
    raw_mb = result.raw_vector_bytes / 1e6
    panels: tuple[tuple[str, list[Measured], float, Callable[[float], str]], ...] = (
        (
            "Build time: training + adding, s",
            [i.build_seconds for i in result.indexes],
            1.0,
            lambda v: f"{_seconds(v)} s",
        ),
        (
            f"Index size, MB (10⁶ bytes); line = raw vectors, {raw_mb:.1f} MB",
            [i.size_bytes for i in result.indexes],
            1e6,
            lambda v: f"{v:.1f}",
        ),
    )
    for n, (xlabel, values, scale, fmt) in enumerate(panels):
        ax = fig.add_axes((0.2 + n * 0.41, bottom, 0.33, plot_height))
        _style(ax, theme)
        ax.grid(False, axis="y")
        medians = [v.median / scale for v in values]
        ax.barh(
            rows,
            medians,
            height=0.6,
            color=theme.series[0],
            xerr=_error_bars(values, scale),
            error_kw={"ecolor": theme.ink, "elinewidth": 1, "capsize": 0},
        )
        top = max(v.max / scale for v in values)
        for row, value in zip(rows, values, strict=True):
            ax.text(
                value.max / scale + top * 0.03,
                row,
                fmt(value.median / scale),
                va="center",
                color=theme.ink,
                fontsize=8,
            )
        ax.set_xlim(0, top * 1.3)
        ax.set_yticks(list(rows), labels if n == 0 else [""] * len(labels))
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        if n == 1:
            ax.axvline(raw_mb, color=theme.ink_secondary, linewidth=1)
    return fig


# --- README block ----------------------------------------------------------------------------


def _flat_case(result: BenchmarkResult) -> SearchCase:
    return next(i for i in result.indexes if i.kind == "flat").searches[0]


def _num(value: float) -> str:
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def _ranged(m: Measured, fmt: Callable[[float], str] = _num) -> str:
    return f"{fmt(m.median)} ({fmt(m.min)}{DASH}{fmt(m.max)})"


def _ratio(r: float) -> str:
    return f"{r:.1f}{TIMES}" if r < 10 else f"{r:,.0f}{TIMES}"


def _setting(case: SearchCase) -> str:
    """The search parameter of one case: ``efSearch 64``, ``nprobe 8``, or a dash for Flat."""
    if case.ef_search is not None:
        return f"efSearch {case.ef_search}"
    if case.nprobe is not None:
        return f"nprobe {case.nprobe}"
    return DASH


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
    flat = _flat_case(result).latency_us.p50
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
            f"**{leads[kind]} fastest {name} setting is {index.label}, {_setting(case)}:** "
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
    flat = _flat_case(result)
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
        f"{index.label} at {_setting(case)} left {case.missing_ids.median:,.0f} of {slots:,} "
        f"result slots empty ({case.missing_ids.min:,.0f}{DASH}{case.missing_ids.max:,.0f})"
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
            lines.append(
                f"| {index.label} | {_setting(case)} "
                f"| {_ranged(case.recall_at_k, lambda v: f'{v:.3f}')} | {_ranged(lat.p50)} "
                f"| {_ranged(lat.p95)} | {_ranged(lat.p99)} | {_ranged(lat.mean)} "
                f"| {_ranged(case.qps, lambda v: f'{v:,.0f}')} "
                f"| {_ranged(dist, lambda v: f'{v:,.0f}') if dist else f'{n_base:,} (all)'} |"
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
        "not needed" if index.train_seconds is None else _ranged(index.train_seconds, _seconds)
    )
    return (
        f"| {index.label} | {training} | {_ranged(index.add_seconds, _seconds)} "
        f"| {_ranged(index.build_seconds, _seconds)} | {size / 1e6:.1f} "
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
