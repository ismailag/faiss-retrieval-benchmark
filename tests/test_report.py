import re
from pathlib import Path

import pytest

from vecbench.bench import run_benchmark
from vecbench.report import block_markers, render_report
from vecbench.results import BenchConfig, BenchmarkResult, SyntheticDataset
from vecbench.search import HnswParams, IvfParams

BLOCK_START, BLOCK_END = block_markers("test")

README = f"""# Title

Intro text that must survive.

{BLOCK_START}
old numbers that must disappear
{BLOCK_END}

Closing text that must survive.
"""


@pytest.fixture(scope="module")
def result() -> BenchmarkResult:
    config = BenchConfig(
        preset="test",
        dataset=SyntheticDataset(n_base=300, n_queries=20, dim=8, n_clusters=3, spread=0.5, seed=2),
        k=5,
        runs=5,
        hnsw=[HnswParams(m=8, ef_construction=20), HnswParams(m=4, ef_construction=10)],
        ef_search=[5, 40],
        ivf=[IvfParams(nlist=4)],
        nprobe=[1, 4],
        build_threads=1,
        search_threads=1,
    )
    return run_benchmark(config)


@pytest.fixture
def readme(tmp_path: Path) -> Path:
    path = tmp_path / "README.md"
    path.write_text(README)
    return path


def block_of(text: str) -> str:
    return text.split(BLOCK_START, 1)[1].split(BLOCK_END, 1)[0]


def test_report_writes_light_and_dark_charts(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    charts = tmp_path / "docs" / "charts"

    written = render_report(result, charts_dir=charts, readme=readme)

    names = sorted(p.name for p in written if p.suffix == ".svg")
    assert names == [
        "build_cost-dark.svg",
        "build_cost-light.svg",
        "recall_latency-dark.svg",
        "recall_latency-light.svg",
    ]
    for name in names:
        assert "<svg" in (charts / name).read_text()


def test_report_replaces_only_the_results_block(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    text = readme.read_text()
    assert text.startswith("# Title\n\nIntro text that must survive.\n\n")
    assert text.endswith("\n\nClosing text that must survive.\n")
    assert "old numbers" not in text
    assert text.count(BLOCK_START) == 1
    assert text.count(BLOCK_END) == 1


def test_report_block_embeds_charts_and_tables(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert 'srcset="docs/charts/recall_latency-dark.svg"' in block
    assert 'src="docs/charts/recall_latency-light.svg"' in block
    assert 'src="docs/charts/build_cost-light.svg"' in block
    flat_row = next(
        line for line in block.splitlines() if line.startswith("| Flat (exact) | \N{EN DASH}")
    )
    assert "| 1.000 (1.000\N{EN DASH}1.000) |" in flat_row
    assert "| HNSW M=4 efC=10 | efSearch 5 |" in block
    assert "| IVF nlist=4 | nprobe 1 |" in block
    assert "300 vectors" in block
    assert result.environment.cpu_model in block


def test_report_lists_training_and_adding_time_separately(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    header = "| Index | Training, s | Adding, s | Build total, s |"
    build_table = block_of(readme.read_text()).split(header, 1)[1]
    training = {
        cells[0].removeprefix("| "): cells[1]
        for cells in (line.split(" | ") for line in build_table.splitlines())
        if cells[0].startswith("| ")
    }
    assert training["Flat (exact)"] == "not needed"
    assert training["HNSW M=8 efC=20"] == "not needed"
    assert training["IVF nlist=4"][0].isdigit()


def test_report_headline_names_fastest_setting_per_family(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "At recall@5 ≥ 0.95, the fastest HNSW setting is" in block
    assert "At the same target, the fastest IVF setting is IVF nlist=4, nprobe" in block
    assert "**HNSW against IVF**, each at its fastest setting above:" in block


def test_report_headline_when_no_setting_reaches_target(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    data = result.model_dump()
    for index in data["indexes"][1:]:
        for case in index["searches"]:
            case["recall_at_k"] = {"median": 0.5, "min": 0.5, "max": 0.5, "values": [0.5] * 5}
    weak = BenchmarkResult.model_validate(data)

    render_report(weak, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "No HNSW setting reached recall@5 ≥ 0.95" in block
    assert "No IVF setting reached recall@5 ≥ 0.95" in block
    assert "HNSW against IVF" not in block


def test_report_states_empty_results_when_present(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    data = result.model_dump()
    data["indexes"][-1]["searches"][0]["missing_ids"] = {
        "median": 4.0,
        "min": 3.0,
        "max": 6.0,
        "values": [4.0, 3.0, 6.0, 4.0, 4.0],
    }
    with_holes = BenchmarkResult.model_validate(data)

    render_report(with_holes, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "IVF nlist=4 at nprobe 1 left 4 of 100 result slots empty" in block
    assert "(3\N{EN DASH}6)" in block


def test_report_has_no_empty_results_sentence_without_empty_results(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    assert "result slots empty" not in block_of(readme.read_text())


def test_report_explains_what_limits_each_index(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "reads all 0.0 MB of vectors for every query" in block
    assert "GB/s" in block
    assert "for HNSW" in block
    assert "for IVF" in block
    assert re.search(
        r"Per distance computed, the median p50 latency is [\d,]+ ns for exact search, "
        r"[\d,]+ ns for the fastest HNSW setting and [\d,]+ ns for the fastest IVF setting\.",
        block,
    )


@pytest.mark.parametrize(
    ("flat_qps", "expected", "absent"),
    [
        (1e12, "Batching shows the difference", "does not separate"),
        (1e-3, "Batching does not separate them on this data", "but "),
    ],
    ids=["exact-gains-most", "exact-gains-least"],
)
def test_report_contrasts_batch_gains_only_when_the_numbers_do(
    result: BenchmarkResult,
    readme: Path,
    tmp_path: Path,
    flat_qps: float,
    expected: str,
    absent: str,
) -> None:
    data = result.model_dump()
    data["indexes"][0]["searches"][0]["qps"] = {
        "median": flat_qps,
        "min": flat_qps,
        "max": flat_qps,
        "values": [flat_qps] * 5,
    }
    changed = BenchmarkResult.model_validate(data)

    render_report(changed, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    batching = block_of(readme.read_text()).split("Batching", 1)[1].split("\n", 1)[0]
    assert expected.removeprefix("Batching") in batching
    assert absent not in batching


def test_report_output_is_reproducible(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    charts = tmp_path / "docs" / "charts"
    render_report(result, charts_dir=charts, readme=readme)
    first = {p.name: p.read_bytes() for p in charts.iterdir()} | {"README": readme.read_bytes()}

    render_report(result, charts_dir=charts, readme=readme)
    second = {p.name: p.read_bytes() for p in charts.iterdir()} | {"README": readme.read_bytes()}

    assert first == second


def test_report_rejects_readme_without_markers(result: BenchmarkResult, tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# No markers here\n")

    with pytest.raises(ValueError, match="marker"):
        render_report(result, charts_dir=tmp_path / "charts", readme=readme)

    assert readme.read_text() == "# No markers here\n"


def test_report_describes_a_synthetic_dataset(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    render_report(result, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "**Setup:** Synthetic Gaussian clusters (3 clusters, spread 0.5, seed 2), 300 " in block
    assert "SHA-256" not in block


def test_report_names_source_license_hash_and_sample_of_a_stored_dataset(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    data = result.model_dump()
    data["dataset"] |= {
        "description": "glove-100-angular (ann-benchmarks)",
        "source": "ann-benchmarks",
        "origin": "glove-100-angular",
        "url": "http://ann-benchmarks.com/glove-100-angular.hdf5",
        "license": "PDDL-1.0",
        "sha256": "ab" * 32,
        "stored_n_base": 1_000,
        "stored_n_queries": 100,
    }
    stored = BenchmarkResult.model_validate(data)

    render_report(stored, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "**Setup:** glove-100-angular (ann-benchmarks), 300 vectors" in block
    assert "the 300 base vectors are a seeded random sample of the 1,000 stored" in block
    assert "the 20 queries are a seeded random sample of the 100 stored" in block
    assert "source http://ann-benchmarks.com/glove-100-angular.hdf5; license PDDL-1.0" in block
    assert f"stored data SHA-256 `{'ab' * 6}`" in block


def test_report_states_ties_only_when_present(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    charts = tmp_path / "docs" / "charts"
    render_report(result, charts_dir=charts, readme=readme)
    assert "Ties at rank" not in block_of(readme.read_text())

    tied = BenchmarkResult.model_validate(result.model_dump() | {"tied_queries": 3})
    render_report(tied, charts_dir=charts, readme=readme)

    assert "**Ties at rank 5.** For 3 of 20 queries, the 5th and 6th" in block_of(
        readme.read_text()
    )


def test_report_writes_only_the_block_of_its_preset(
    result: BenchmarkResult, tmp_path: Path
) -> None:
    other_start, other_end = block_markers("other")
    readme = tmp_path / "README.md"
    readme.write_text(
        f"{BLOCK_START}\nold numbers\n{BLOCK_END}\n\n{other_start}\nkeep me\n{other_end}\n"
    )

    render_report(result, charts_dir=tmp_path / "charts", readme=readme)

    text = readme.read_text()
    assert "old numbers" not in text
    assert f"{other_start}\nkeep me\n{other_end}" in text
    assert "from the `test` benchmark result" in block_of(text)


def test_report_names_the_missing_markers_of_its_preset(
    result: BenchmarkResult, tmp_path: Path
) -> None:
    readme = tmp_path / "README.md"
    start, end = block_markers("other")
    readme.write_text(f"{start}\n{end}\n")

    with pytest.raises(ValueError, match="<!-- results:test:start -->"):
        render_report(result, charts_dir=tmp_path / "charts", readme=readme)


def test_report_names_only_the_sampled_part_of_a_stored_dataset(
    result: BenchmarkResult, readme: Path, tmp_path: Path
) -> None:
    data = result.model_dump()
    data["dataset"] |= {"sha256": "ab" * 32, "stored_n_base": 300, "stored_n_queries": 100}
    queries_sampled = BenchmarkResult.model_validate(data)

    render_report(queries_sampled, charts_dir=tmp_path / "docs" / "charts", readme=readme)

    block = block_of(readme.read_text())
    assert "the 20 queries are a seeded random sample of the 100 stored" in block
    assert "base vectors are a seeded random sample" not in block
