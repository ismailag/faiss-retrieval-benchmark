from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from vecbench.cli import main
from vecbench.datasets import make_dataset
from vecbench.projection import (
    FittedMap,
    ParamValue,
    PcaProjection,
    Projection,
    TsneProjection,
)
from vecbench.projection_bench import (
    PRESETS,
    SAMPLE_SEED,
    WARMUP_ROWS,
    ProjectionBenchResult,
    ProjectionPreset,
    report_table,
    run_projection_bench,
)
from vecbench.search import Vectors
from vecbench.store import Source, StoredDatasetError, read_manifest, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    vectors = make_dataset(n_base=500, n_queries=5, dim=16, n_clusters=6, spread=0.5, seed=1)
    write_dataset(root, "tiny", vectors.base, vectors.queries, source=PRIVATE)
    return root


def preset(*projections: Projection, seeds: tuple[int, ...]) -> ProjectionPreset:
    return ProjectionPreset(
        n_points=400, projections=projections, dims=(2,), seeds=seeds, n_queries=None
    )


@pytest.fixture(scope="module")
def pca_result(data_root: Path) -> ProjectionBenchResult:
    return run_projection_bench(
        "test",
        preset(PcaProjection(), seeds=(7, 11, 23, 31, 47)),
        dataset="tiny",
        expect_sha256=None,
        data_root=data_root,
        progress=lambda _: None,
    )


def test_each_run_is_recorded_and_summarized_as_median_and_range(
    pca_result: ProjectionBenchResult,
) -> None:
    (case,) = pca_result.cases
    assert (case.method, case.dim, case.threads) == ("pca", 2, 1)
    assert [r.round for r in case.runs] == [1, 2, 3, 4, 5]
    assert [r.seed for r in case.runs] == [7, 11, 23, 31, 47]
    assert all(r.error is None for r in case.runs)
    assert [q.k for q in case.quality] == [5, 10, 20, 50]
    assert case.fit_seconds is not None
    assert case.fit_seconds.values == [r.fit_seconds for r in case.runs]
    assert case.fit_seconds.min <= case.fit_seconds.median <= case.fit_seconds.max
    assert case.peak_rss_growth_mib is not None
    # PCA has no randomness: every run draws the same map, so the quality has no range.
    recall = case.quality[1].recall
    assert recall.min == recall.max == recall.median
    assert 0.0 < recall.median < 1.0
    assert pca_result.failed_runs == 0


def test_the_result_records_the_population_and_names_no_private_source(
    pca_result: ProjectionBenchResult, data_root: Path
) -> None:
    config = pca_result.config
    assert (config.n_points, config.n_queries, config.sample_seed) == (400, 400, SAMPLE_SEED)
    assert config.sha256 == read_manifest(data_root, "tiny").sha256
    assert config.seeds == [7, 11, 23, 31, 47]
    assert pca_result.dataset.stored_n_base == 500
    assert pca_result.dataset.origin is None
    assert "private-host" not in pca_result.model_dump_json()
    assert pca_result.environment.numpy


def test_the_result_file_reads_back_the_same(
    pca_result: ProjectionBenchResult, tmp_path: Path
) -> None:
    path = tmp_path / "out" / "projection.json"

    pca_result.write(path)

    assert ProjectionBenchResult.read(path) == pca_result


def test_the_report_has_a_row_per_configuration_with_its_range(
    pca_result: ProjectionBenchResult,
) -> None:
    table = report_table(pca_result)

    assert "| recall@5 | recall@10 | recall@20 | recall@50 |" in table
    assert "| pca 2-D |" in table
    assert "| fit s | threads | peak MiB | failed |" in table
    pca_row = next(line for line in table.splitlines() if line.startswith("| pca 2-D |"))
    assert pca_row.split(" | ")[-3] == "1"  # the threads cell
    assert "0/5 |" in table
    assert "400 of 500 vectors" in table


def test_configurations_alternate_within_each_round_and_a_failed_run_is_recorded(
    data_root: Path,
) -> None:
    lines: list[str] = []
    too_few_vectors = TsneProjection(perplexity=200, threads=1)

    result = run_projection_bench(
        "test",
        preset(PcaProjection(), too_few_vectors, seeds=(7, 11)),
        dataset="tiny",
        expect_sha256=None,
        data_root=data_root,
        progress=lines.append,
    )

    assert [line.split(":")[0].split("] ")[1].split(" ")[0] for line in lines] == [
        "pca",
        "tsne",
        "pca",
        "tsne",
    ]
    failed = result.cases[1]
    assert all(r.error and "needs more than 600 vectors" in r.error for r in failed.runs)
    assert (failed.fit_seconds, failed.quality) == (None, [])
    assert result.failed_runs == 2
    assert "FAILED" in lines[1]


def test_a_dataset_with_another_sha256_is_refused(data_root: Path) -> None:
    with pytest.raises(StoredDatasetError, match="expected 0000"):
        run_projection_bench(
            "test",
            preset(PcaProjection(), seeds=(7,)),
            dataset="tiny",
            expect_sha256="0" * 64,
            data_root=data_root,
            progress=lambda _: None,
        )


def test_the_cli_runs_a_preset_writes_its_result_and_reports_it(
    data_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "smoke.json"
    args = ["--preset", "smoke", "--dataset", "tiny", "--data-dir", str(data_root)]

    assert main(["projection", "bench", *args, "--out", str(out)]) == 0
    result = ProjectionBenchResult.read(out)
    assert [c.method for c in result.cases] == ["pca", "tsne", "umap"]
    assert result.config.n_points == 500  # the smoke preset's 1,000, capped at the dataset
    capsys.readouterr()

    assert main(["projection", "report", str(out)]) == 0
    assert "| tsne 2-D (perplexity 30, n_iter 500) |" in capsys.readouterr().out


def test_the_cli_exits_non_zero_when_a_run_fails(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = preset(TsneProjection(perplexity=200, threads=1), seeds=(7,))
    monkeypatch.setitem(PRESETS, "failing", failing)
    out = tmp_path / "failing.json"

    args = ["--preset", "failing", "--dataset", "tiny", "--data-dir", str(data_root)]
    code = main(["projection", "bench", *args, "--out", str(out)])

    assert code == 2
    assert ProjectionBenchResult.read(out).failed_runs == 1


def test_a_published_preset_on_another_dataset_needs_an_out_path(data_root: Path) -> None:
    args = ["projection", "bench", "--preset", "glove-3k", "--dataset", "tiny"]

    assert main([*args, "--data-dir", str(data_root)]) == 2


def test_the_published_preset_covers_every_requested_configuration() -> None:
    glove = PRESETS["glove-3k"]
    params = [(p.method, p.params()) for p in glove.projections]

    assert glove.n_points == 3_000
    assert glove.dims == (2, 3)
    assert len(glove.seeds) == 5
    assert ("pca", {"solver": "covariance eigh"}) in params
    tsne = [p for m, p in params if m == "tsne" and p["n_iter"] == 750]
    assert sorted(p["perplexity"] for p in tsne) == [5, 10, 15, 30, 50]
    assert all(p["initialization"] == "pca" and p["learning_rate"] == "auto" for p in tsne)
    umap = {(p["n_neighbors"], p["min_dist"]) for m, p in params if m == "umap"}
    assert umap == {(n, d) for n in (5, 10, 15, 30, 50) for d in (0.0, 0.1, 0.3)}


@dataclass(frozen=True)
class Hungry:
    """PCA that first holds ``fit_mib`` of memory. Its first fit, the warm-up, holds
    ``WARMUP_MIB`` instead, as importing a library or compiling with numba does."""

    method: ClassVar[str] = "hungry"
    threads: ClassVar[int] = 1
    fit_mib: int

    def params(self) -> dict[str, ParamValue]:
        return {"fit_mib": self.fit_mib}

    def fit(self, x: Vectors, dim: int, seed: int) -> FittedMap:
        mib = WARMUP_MIB if len(x) == WARMUP_ROWS else self.fit_mib
        held = np.ones(mib * 2**20 // 8)  # written, so resident
        fitted = PcaProjection().fit(x, dim, seed)
        del held
        return fitted


WARMUP_MIB = 300


def test_peak_memory_counts_the_fit_and_not_the_warm_up(data_root: Path) -> None:
    result = run_projection_bench(
        "test",
        preset(Hungry(fit_mib=100), seeds=(7,)),
        dataset="tiny",
        expect_sha256=None,
        data_root=data_root,
        progress=lambda _: None,
    )

    (run,) = result.cases[0].runs
    assert run.error is None
    assert run.peak_rss_growth_mib is not None
    assert 95 <= run.peak_rss_growth_mib < 150
