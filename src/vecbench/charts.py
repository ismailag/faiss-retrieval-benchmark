"""SVG charts of a benchmark result, drawn for GitHub's light and dark themes.

Colors come from a palette checked for color-vision deficiency in both modes: hue encodes the
HNSW ``M`` value or IVF, and marker shape encodes ``efConstruction`` (HNSW) or ``nlist`` (IVF,
dashed lines), so no series is identified by color alone. Every value comes from the result.
"""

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
from vecbench.results import BenchmarkResult, IndexResult, Measured, SearchCase

TIMES = "\N{MULTIPLICATION SIGN}"
DASH = "\N{EN DASH}"
HNSW_MARKERS = ("o", "s")
"""One marker per HNSW efConstruction value."""
IVF_MARKERS = ("^", "v")
"""One marker per IVF nlist value. None of these is used for HNSW or for Flat ("D")."""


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


def figures(result: BenchmarkResult, theme: Theme) -> dict[str, Figure]:
    """The charts of ``result`` in one theme, by file name stem."""
    return {
        "recall_latency": _recall_latency_figure(result, theme),
        "build_cost": _build_cost_figure(result, theme),
    }


def write_charts(result: BenchmarkResult, charts_dir: Path) -> list[Path]:
    """Draw every chart of ``result`` in the light and the dark theme as SVG files."""
    charts_dir.mkdir(parents=True, exist_ok=True)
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
            for name, figure in figures(result, theme).items():
                path = charts_dir / f"{name}-{theme.name}.svg"
                write_atomically(path, partial(_save_svg, figure))
                written.append(path)
    return written


def flat_case(result: BenchmarkResult) -> SearchCase:
    return next(i for i in result.indexes if i.kind == "flat").searches[0]


def search_setting_label(case: SearchCase) -> str:
    """The search parameter of one case: ``efSearch 64``, ``nprobe 8``, or a dash for Flat."""
    if case.ef_search is not None:
        return f"efSearch {case.ef_search}"
    if case.nprobe is not None:
        return f"nprobe {case.nprobe}"
    return DASH


# --- drawing ----------------------------------------------------------------------------------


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


def _thousands(value: float, _pos: int | None) -> str:
    return f"{value:,.0f}"


def format_seconds(value: float) -> str:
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
        search_setting_label(case),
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

    flat = flat_case(result)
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
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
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
            lambda v: f"{format_seconds(v)} s",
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
