"""Charts and the README results block, generated from a benchmark result.

Every number in the block comes from the result file, so the README never holds hand-copied
numbers. Each chart is drawn twice, for GitHub's light and dark themes. Colors come from a
palette checked for color-vision deficiency in both modes: hue encodes HNSW ``M`` and marker
shape encodes ``efConstruction``, so no series is identified by color alone.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from vecbench.bench import BenchmarkResult, IndexResult, Measured, SearchCase

BLOCK_START = "<!-- results:start -->"
BLOCK_END = "<!-- results:end -->"
RECALL_TARGET = 0.95
TIMES = "\N{MULTIPLICATION SIGN}"
DASH = "\N{EN DASH}"
MARKERS = ("o", "s", "^", "D")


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


def render_report(result: BenchmarkResult, *, charts_dir: Path, readme: Path) -> list[Path]:
    """Write light and dark SVG charts and replace the README block between the markers."""
    text = readme.read_text()
    if (
        text.count(BLOCK_START) != 1
        or text.count(BLOCK_END) != 1
        or text.index(BLOCK_START) > text.index(BLOCK_END)
    ):
        raise ValueError(
            f"{readme.name} must contain the results markers {BLOCK_START} and {BLOCK_END} "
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
                draw(result, theme).savefig(path, format="svg", metadata={"Date": None})
                written.append(path)

    charts_rel = Path(os.path.relpath(charts_dir, readme.parent)).as_posix()
    before, rest = text.split(BLOCK_START, 1)
    after = rest.split(BLOCK_END, 1)[1]
    readme.write_text(before + _block(result, charts_rel) + after)
    written.append(readme)
    return written


# --- charts ----------------------------------------------------------------------------------


def _footer(result: BenchmarkResult) -> str:
    ds, env = result.config.dataset, result.environment
    return (
        f"Synthetic clusters: {ds.n_base:,} vectors {TIMES} {ds.dim}-d, {ds.n_clusters} clusters, "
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


def _err(values: list[Measured]) -> list[list[float]]:
    return [[v.median - v.min for v in values], [v.max - v.median for v in values]]


def _recall_latency_figure(result: BenchmarkResult, theme: Theme) -> Figure:
    k = result.config.k
    hnsw = [i for i in result.indexes if i.hnsw is not None]
    ms = sorted({i.hnsw.m for i in hnsw if i.hnsw})
    ef_cs = sorted({i.hnsw.ef_construction for i in hnsw if i.hnsw})
    if len(ms) > len(theme.series) or len(ef_cs) > len(MARKERS):
        raise ValueError("too many HNSW configurations to encode with the validated palette")

    height = 5.4
    fig = _figure(
        theme,
        height,
        f"Recall@{k} against single-query latency",
        "Each line sweeps efSearch for one HNSW build; higher and further left is better.",
        _footer(result),
    )
    bottom, plot_height = _plot_area(height)
    ax = fig.add_axes((0.09, bottom, 0.88, plot_height))
    _style(ax, theme)

    for index in hnsw:
        assert index.hnsw is not None
        p50 = [c.latency_us.p50 for c in index.searches]
        recall = [c.recall_at_k for c in index.searches]
        ax.errorbar(
            [v.median for v in p50],
            [v.median for v in recall],
            xerr=_err(p50),
            yerr=_err(recall),
            color=theme.series[ms.index(index.hnsw.m)],
            marker=MARKERS[ef_cs.index(index.hnsw.ef_construction)],
            linewidth=1.5,
            elinewidth=1,
            capsize=0,
            label=index.label,
            markersize=6,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
        )

    first = hnsw[0].searches
    for case, offset, align in ((first[0], (6, -12), "left"), (first[-1], (-6, 7), "right")):
        ax.annotate(
            f"efSearch {case.ef_search}",
            (case.latency_us.p50.median, case.recall_at_k.median),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            color=theme.ink_secondary,
            fontsize=8,
        )

    flat = _flat(result)
    ax.errorbar(
        [flat.latency_us.p50.median],
        [flat.recall_at_k.median],
        xerr=_err([flat.latency_us.p50]),
        color=theme.ink,
        marker="D",
        linestyle="none",
        elinewidth=1,
        capsize=0,
        label="Flat (exact)",
        markersize=6,
        markeredgecolor=theme.surface,
        markeredgewidth=1.5,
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
        "HNSW buys its speed with graph construction time and extra memory for the links.",
        _footer(result),
    )
    bottom, plot_height = _plot_area(height)
    raw_mb = result.raw_vector_bytes / 1e6
    panels: tuple[tuple[str, list[Measured], float, Callable[[float], str]], ...] = (
        (
            "Build time (index.add), s",
            [i.add_seconds for i in result.indexes],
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
            xerr=[
                [(v.median - v.min) / scale for v in values],
                [(v.max - v.median) / scale for v in values],
            ],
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


def _flat(result: BenchmarkResult) -> SearchCase:
    return next(i for i in result.indexes if i.kind == "flat").searches[0]


def _num(value: float) -> str:
    return f"{value:.1f}" if value < 100 else f"{value:,.0f}"


def _ranged(m: Measured, fmt: Callable[[float], str] = _num) -> str:
    return f"{fmt(m.median)} ({fmt(m.min)}{DASH}{fmt(m.max)})"


def _ratio(r: float) -> str:
    return f"{r:.1f}{TIMES}" if r < 10 else f"{r:,.0f}{TIMES}"


def _headline(result: BenchmarkResult) -> str:
    k, n_base = result.config.k, result.config.dataset.n_base
    flat = _flat(result).latency_us.p50
    candidates = [
        (index, case)
        for index in result.indexes
        if index.kind == "hnsw"
        for case in index.searches
        if case.recall_at_k.median >= RECALL_TARGET
    ]
    if not candidates:
        return f"No HNSW setting reached recall@{k} ≥ {RECALL_TARGET} in this run."
    index, case = min(candidates, key=lambda ic: ic[1].latency_us.p50.median)
    p50 = case.latency_us.p50
    if p50.max >= flat.min and p50.min <= flat.max:
        comparison = "no measurable difference: the run-to-run ranges overlap"
    elif p50.median < flat.median:
        comparison = f"{_ratio(flat.median / p50.median)} lower; the ranges do not overlap"
    else:
        comparison = f"{_ratio(p50.median / flat.median)} higher; the ranges do not overlap"
    text = (
        f"**At recall@{k} ≥ {RECALL_TARGET}, the fastest HNSW setting is {index.label}, "
        f"efSearch {case.ef_search}:** recall@{k} {case.recall_at_k.median:.3f}, p50 latency "
        f"{_num(p50.median)} µs against {_num(flat.median)} µs for exact search ({comparison})."
    )
    if case.distance_computations_per_query is not None:
        ndis = case.distance_computations_per_query.median
        text += (
            f" It computes {ndis:,.0f} distances per query instead of {n_base:,} "
            f"({_ratio(n_base / ndis)} fewer)."
        )
    return text


def _limiters(result: BenchmarkResult) -> str:
    flat = _flat(result)
    raw_mb = result.raw_vector_bytes / 1e6
    gb_per_s = result.raw_vector_bytes / (flat.latency_us.p50.median * 1e-6) / 1e9

    def batch_gain(case: SearchCase) -> float:
        """Batch QPS relative to the single-query rate (1 / mean latency)."""
        return case.qps.median * case.latency_us.mean.median * 1e-6

    hnsw_gains = [batch_gain(c) for i in result.indexes if i.kind == "hnsw" for c in i.searches]
    return (
        f"**What limits each index.** Exact search reads all {raw_mb:.1f} MB of vectors for "
        f"every query; at the median single-query latency that is {gb_per_s:.1f} GB/s, "
        "consistent with a memory-bandwidth bound on one core. HNSW is bound by the distances "
        "it computes and the scattered memory reads behind them: its latency rises with the "
        "distance computations per query in the table. Batching shows the difference: one "
        f"call with all {result.config.dataset.n_queries:,} queries gives "
        f"{batch_gain(flat):.1f}{TIMES} the single-query rate for exact search, because the "
        "matrix multiply reuses each loaded vector across queries, but "
        f"{min(hnsw_gains):.1f}{TIMES}{DASH}{max(hnsw_gains):.1f}{TIMES} for HNSW."
    )


def _picture(charts_rel: str, name: str, alt: str) -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="{charts_rel}/{name}-dark.svg">\n'
        f'  <img alt="{alt}" src="{charts_rel}/{name}-light.svg">\n'
        "</picture>"
    )


def _setup(result: BenchmarkResult) -> str:
    c, ds, env = result.config, result.config.dataset, result.environment
    commit = f"`{env.git_commit[:7]}`" if env.git_commit else "unknown"
    if env.git_dirty:
        commit += " (uncommitted changes present)"
    return (
        f"**Setup:** {ds.n_base:,} vectors {TIMES} {ds.dim}-d ({ds.n_clusters} Gaussian clusters, "
        f"spread {ds.spread}, seed {ds.seed}), {ds.n_queries:,} queries, k={c.k}, cosine "
        f"similarity. {env.cpu_model}, {env.logical_cpus} logical CPUs, {env.os}. Python "
        f"{env.python}, FAISS {env.faiss}, NumPy {env.numpy}. Build threads {env.build_threads}, "
        f"batch-search threads {env.search_threads}, latency on {env.latency_threads} thread, "
        f"{env.cache} cache. {c.runs} runs per case in alternating order; values are medians "
        f"with min{DASH}max ranges. Code commit {commit}, run finished "
        f"{env.finished_at:%Y-%m-%d %H:%M} UTC."
    )


def _search_table(result: BenchmarkResult) -> list[str]:
    k, n_base = result.config.k, result.config.dataset.n_base
    lines = [
        f"| Index | efSearch | Recall@{k} | p50 µs | p95 µs | p99 µs | Mean µs | QPS (batch) "
        "| Distances / query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index in result.indexes:
        for case in index.searches:
            lat = case.latency_us
            dist = case.distance_computations_per_query
            lines.append(
                f"| {index.label} | {case.ef_search if case.ef_search is not None else DASH} "
                f"| {_ranged(case.recall_at_k, lambda v: f'{v:.3f}')} | {_ranged(lat.p50)} "
                f"| {_ranged(lat.p95)} | {_ranged(lat.p99)} | {_ranged(lat.mean)} "
                f"| {_ranged(case.qps, lambda v: f'{v:,.0f}')} "
                f"| {_ranged(dist, lambda v: f'{v:,.0f}') if dist else f'{n_base:,} (all)'} |"
            )
    return lines


def _build_table(result: BenchmarkResult) -> list[str]:
    lines = [
        "| Index | Build time (index.add), s | Training | Size, MB | Size / raw vectors |",
        "|---|---:|---|---:|---:|",
    ]
    for index in result.indexes:
        lines.append(_build_row(index, result.raw_vector_bytes))
    return lines


def _build_row(index: IndexResult, raw_bytes: int) -> str:
    size = index.size_bytes.median
    return (
        f"| {index.label} | {_ranged(index.add_seconds, _seconds)} | not needed "
        f"| {size / 1e6:.1f} | {size / raw_bytes:.2f}{TIMES} |"
    )


def _block(result: BenchmarkResult, charts_rel: str) -> str:
    k = result.config.k
    parts = [
        BLOCK_START,
        "<!-- Generated by `vecbench report` from results/benchmark.json. Do not edit. -->",
        "",
        _headline(result),
        "",
        _picture(
            charts_rel,
            "recall_latency",
            f"Recall@{k} against p50 latency for each HNSW build and for exact search",
        ),
        "",
        _picture(charts_rel, "build_cost", "Build time and index size for each index"),
        "",
        _limiters(result),
        "",
        _setup(result),
        "",
        "<details>",
        "<summary>Full results: every index and efSearch value</summary>",
        "",
        *_search_table(result),
        "",
        *_build_table(result),
        "",
        "</details>",
        BLOCK_END,
    ]
    return "\n".join(parts)
