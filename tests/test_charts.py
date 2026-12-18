from pathlib import Path

import pytest

from vecbench.charts import (
    THEMES,
    figures,
    flat_case,
    format_seconds,
    search_setting_label,
    write_charts,
)
from vecbench.results import BenchmarkResult


def _texts(result: BenchmarkResult, name: str) -> list[str]:
    """Every text a chart shows: figure titles, subtitle and footer, and the axis labels."""
    figure = figures(result, THEMES[0])[name]
    labels = [label for ax in figure.axes for label in (ax.get_xlabel(), ax.get_ylabel())]
    return [text.get_text() for text in figure.texts] + labels


def test_search_setting_labels_name_the_parameter_of_each_family(result: BenchmarkResult) -> None:
    labels = [search_setting_label(index.searches[0]) for index in result.indexes]

    assert labels == ["\N{EN DASH}", "efSearch 5", "efSearch 5", "nprobe 1"]
    assert flat_case(result) is result.indexes[0].searches[0]


@pytest.mark.parametrize(("value", "text"), [(0.12345, "0.123"), (1.0, "1.0"), (12.34, "12.3")])
def test_format_seconds_keeps_three_decimals_below_one_second(value: float, text: str) -> None:
    assert format_seconds(value) == text


@pytest.mark.parametrize("name", ["recall_latency", "build_cost"])
def test_each_chart_names_its_dataset_hardware_and_run_count(
    result: BenchmarkResult, name: str
) -> None:
    footer = next(text for text in _texts(result, name) if "runs" in text)

    assert result.dataset.description in footer
    assert result.environment.cpu_model in footer
    assert f"median of {result.config.runs} runs" in footer
    assert "min\N{EN DASH}max range" in footer


def test_chart_axes_state_their_units(result: BenchmarkResult) -> None:
    assert "p50 latency per query (µs, log scale)" in _texts(result, "recall_latency")
    assert f"recall@{result.config.k}" in _texts(result, "recall_latency")
    build = _texts(result, "build_cost")
    assert "Build time: training + adding, s" in build
    assert any(label.startswith("Index size, MB") for label in build)


def test_write_charts_gives_identical_files_on_a_rerun(
    result: BenchmarkResult, tmp_path: Path
) -> None:
    first = {p.name: p.read_bytes() for p in write_charts(result, tmp_path / "a")}
    second = {p.name: p.read_bytes() for p in write_charts(result, tmp_path / "b")}

    assert sorted(first) == [
        "build_cost-dark.svg",
        "build_cost-light.svg",
        "recall_latency-dark.svg",
        "recall_latency-light.svg",
    ]
    assert first == second


def test_recall_chart_refuses_more_builds_than_the_palette_can_encode(
    result: BenchmarkResult,
) -> None:
    data = result.model_dump()
    hnsw = next(i for i in data["indexes"] if i["kind"] == "hnsw")
    for m in (40, 41, 42):
        data["indexes"].append({**hnsw, "label": f"HNSW M={m}", "hnsw": {**hnsw["hnsw"], "m": m}})
    crowded = BenchmarkResult.model_validate(data)

    with pytest.raises(ValueError, match="too many index configurations"):
        figures(crowded, THEMES[0])
