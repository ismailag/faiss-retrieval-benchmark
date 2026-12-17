import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pytest
from botocore.stub import Stubber
from qdrant_client import QdrantClient, models

from vecbench.bench import PRESETS, run_benchmark
from vecbench.cli import main
from vecbench.databases import import_qdrant, import_s3vectors
from vecbench.datasets import make_dataset
from vecbench.report import block_markers
from vecbench.results import BenchmarkResult, Publication, load_result
from vecbench.sources import ANN_BENCHMARKS, AnnBenchmarksFile
from vecbench.store import Manifest, Source, load_dataset, write_dataset

AnnFileWriter = Callable[..., AnnBenchmarksFile]
"""The ``ann_file`` fixture (tests/conftest.py)."""


def test_bench_smoke_writes_a_valid_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results" / "benchmark.json"

    code = main(["bench", "--preset", "smoke", "--out", str(out)])

    assert code == 0
    result = load_result(out)
    assert result.config.preset == "smoke"
    assert result.config.runs == 5
    assert str(out) in capsys.readouterr().out


def test_bench_runs_override_is_applied(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.json"

    assert main(["bench", "--preset", "smoke", "--runs", "6", "--out", str(out)]) == 0
    assert load_result(out).config.runs == 6


def test_bench_rejects_fewer_than_five_runs_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "benchmark.json"

    code = main(["bench", "--preset", "smoke", "--runs", "3", "--out", str(out)])

    assert code == 2
    assert not out.exists()
    assert "runs" in capsys.readouterr().err


def test_bench_with_report_writes_result_charts_and_readme_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    start, end = block_markers("smoke")
    Path("README.md").write_text(f"# Demo\n\n{start}\n{end}\n")

    assert main(["bench", "--preset", "smoke", "--report"]) == 0

    # An unpublished preset never overwrites a published result.
    assert load_result(Path("results/smoke.json")).config.preset == "smoke"
    assert not Path("results/benchmark.json").exists()
    assert Path("docs/charts/smoke/recall_latency-light.svg").exists()
    assert "the fastest HNSW setting" in Path("README.md").read_text()


def test_report_renders_from_an_existing_result(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.json"
    readme = tmp_path / "README.md"
    readme.write_text("{}\n{}\n".format(*block_markers("smoke")))
    assert main(["bench", "--preset", "smoke", "--out", str(out)]) == 0

    code = main(
        ["report", "--result", str(out), "--charts", str(tmp_path / "c"), "--readme", str(readme)]
    )

    assert code == 0
    assert (tmp_path / "c" / "build_cost-dark.svg").exists()
    assert "Flat (exact)" in readme.read_text()


def test_report_without_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["report", "--result", str(tmp_path / "missing.json")])

    assert code == 2
    assert "vecbench bench" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content", ['{"schema_version": 2}', "not json"], ids=["old-schema", "not-json"]
)
def test_report_on_an_invalid_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    path = tmp_path / "benchmark.json"
    path.write_text(content)

    code = main(["report", "--result", str(path)])

    assert code == 2
    err = capsys.readouterr().err
    assert f"invalid result file {path}" in err
    assert "vecbench bench" in err


@pytest.mark.parametrize(
    "content", ['{"schema_version": 2}', "not json"], ids=["old-schema", "not-json"]
)
def test_report_without_arguments_on_an_invalid_published_result_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "glove-100.json").write_text(content)

    assert main(["report"]) == 2
    err = capsys.readouterr().err
    assert "invalid result file results/glove-100.json" in err
    assert "vecbench bench --published" in err


def test_report_without_arguments_rejects_a_result_of_another_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["bench", "--preset", "smoke", "--out", "results/glove-100.json"]) == 0

    assert main(["report"]) == 2
    assert "holds preset 'smoke'" in capsys.readouterr().err


def test_openapi_prints_the_api_schema(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["openapi"]) == 0

    schema = json.loads(capsys.readouterr().out)
    assert "/api/playground/search" in schema["paths"]


def test_openapi_writes_a_file(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"

    assert main(["openapi", "--out", str(out)]) == 0
    assert "/api/benchmarks/{name}" in json.loads(out.read_text())["paths"]


def test_serve_listens_on_localhost_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: calls.append(kwargs))

    assert main(["serve"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8000}]


@pytest.mark.parametrize(
    ("host", "warned"),
    [
        ("127.0.0.1", False),
        ("localhost", False),
        ("::1", False),
        ("0.0.0.0", True),
        ("example.org", True),
    ],
)
def test_serve_warns_when_it_listens_beyond_this_machine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], host: str, warned: bool
) -> None:
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: None)

    assert main(["serve", "--host", host]) == 0
    assert ("no authentication" in capsys.readouterr().err) == warned


def test_bench_rejects_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--preset", "huge", "--out", str(tmp_path / "x.json")])

    assert exit_info.value.code == 2


def _store(root: Path, name: str) -> Manifest:
    # Enough vectors for the smoke preset's 64 IVF lists (FAISS asks for 39 per list).
    data = make_dataset(n_base=2_600, n_queries=40, dim=6, n_clusters=4, spread=0.5, seed=5)
    source = Source(kind="test", origin="unit test", public=False)
    return write_dataset(root, name, data.base, data.queries, source=source)


def test_bench_runs_a_preset_on_a_stored_dataset(tmp_path: Path) -> None:
    manifest = _store(tmp_path / "data", "tiny")
    out = tmp_path / "tiny.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "tiny",
            "--data-dir",
            str(tmp_path / "data"),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    result = load_result(out)
    assert result.config.dataset.kind == "stored"
    assert result.dataset.sha256 == manifest.sha256
    assert (result.dataset.n_base, result.dataset.n_queries, result.dataset.dim) == (2_600, 40, 6)


def test_bench_on_a_missing_dataset_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "x.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "absent",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert code == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "no stored dataset 'absent'" in err
    assert "vecbench data import" in err


def test_bench_on_a_changed_dataset_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(tmp_path, "edited")
    np.save(tmp_path / "edited" / "queries.npy", np.ones((40, 6), dtype=np.float32))
    out = tmp_path / "x.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "edited",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert code == 2
    assert not out.exists()
    assert "changed after the import" in capsys.readouterr().err


def test_data_import_ann_benchmarks_from_a_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ann_file: AnnFileWriter,
) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5")
    monkeypatch.setitem(ANN_BENCHMARKS, spec.name, spec)
    data = tmp_path / "data"

    code = main(
        [
            *("data", "import", "ann-benchmarks", "--dataset", "tiny-angular"),
            *("--file", str(tmp_path / "tiny.hdf5"), "--data-dir", str(data)),
        ]
    )

    assert code == 0
    manifest = load_dataset(data, "tiny-angular").manifest
    out = capsys.readouterr().out
    assert "imported tiny-angular: 80 base vectors, 6 queries, 8-d" in out
    assert manifest.sha256 in out


def test_data_import_rejects_a_file_with_another_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ann_file: AnnFileWriter
) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    code = main(
        [
            *("data", "import", "ann-benchmarks", "--dataset", "glove-100-angular"),
            *("--file", str(tmp_path / "tiny.hdf5"), "--data-dir", str(tmp_path / "data")),
        ]
    )

    assert code == 2
    assert "expected 485,413,888 bytes" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()


def test_data_import_rejects_an_unknown_dataset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["data", "import", "ann-benchmarks", "--dataset", "sift-1b", "--data-dir", "x"])

    assert exit_info.value.code == 2


def test_bench_published_runs_and_reports_every_published_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    markers = [m for preset in ("smoke-b", "smoke") for m in block_markers(preset)]
    Path("README.md").write_text("\n".join(markers) + "\n")

    assert main(["bench", "--published", "--report"]) == 0

    assert load_result(Path("results/b.json")).config.preset == "smoke-b"
    assert load_result(Path("results/benchmark.json")).config.preset == "smoke"
    assert Path("docs/charts/b/build_cost-dark.svg").exists()
    assert Path("docs/charts/build_cost-dark.svg").exists()
    readme = Path("README.md").read_text()
    assert "from the `smoke-b` benchmark result" in readme
    assert "from the `smoke` benchmark result" in readme

    Path("README.md").write_text("\n".join(markers) + "\n")
    assert main(["report"]) == 0
    assert Path("README.md").read_text() == readme


def test_bench_published_writes_reports_only_after_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A report rewrites the README; a run that started after it would record the tree as dirty.
    monkeypatch.chdir(tmp_path)
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    original = "\n".join(m for preset in ("smoke-b", "smoke") for m in block_markers(preset))
    Path("README.md").write_text(original + "\n")
    seen_at_start: list[str] = []

    def recording_run(*args: Any, **kwargs: Any) -> BenchmarkResult:
        seen_at_start.append(Path("README.md").read_text())
        return run_benchmark(*args, **kwargs)

    monkeypatch.setattr("vecbench.cli.run_benchmark", recording_run)

    assert main(["bench", "--published", "--report"]) == 0

    assert seen_at_start == [original + "\n"] * 2
    assert Path("README.md").read_text() != original + "\n"


def test_bench_published_records_the_tree_as_it_was_before_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each published run writes its result file, which git tracks; the next run must not
    # record that file as an uncommitted change to the code it ran.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    Path("results").mkdir()
    for name in ("b.json", "benchmark.json"):
        (Path("results") / name).write_text("{}\n")

    def git(*args: str) -> str:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        done = subprocess.run(["git", *identity, *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()

    git("init", "-q")
    git("add", "results/b.json", "results/benchmark.json")
    git("commit", "-q", "-m", "published results")
    head = git("rev-parse", "HEAD")

    assert main(["bench", "--published"]) == 0

    for name in ("b.json", "benchmark.json"):
        environment = load_result(Path("results") / name).environment
        assert (environment.git_commit, environment.git_dirty) == (head, False)


@pytest.mark.parametrize("extra", [["--out", "x.json"], ["--charts", "c"], ["--dataset", "d"]])
def test_bench_published_rejects_a_single_output(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", "--published", *extra]) == 2
    assert "--published" in capsys.readouterr().err


def test_report_without_arguments_needs_the_published_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["report"]) == 2
    assert "vecbench bench --published" in capsys.readouterr().err


def test_data_import_file_holds_out_queries_and_benchmarks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vectors = make_dataset(n_base=2_700, n_queries=0, dim=6, n_clusters=4, spread=0.5, seed=8)
    np.save(tmp_path / "vectors.npy", vectors.base)
    data = tmp_path / "data"

    code = main(
        [
            *("data", "import", "file", str(tmp_path / "vectors.npy"), "--name", "mine"),
            *("--n-queries", "100", "--seed", "3", "--data-dir", str(data)),
        ]
    )

    assert code == 0
    assert "imported mine: 2,600 base vectors, 100 queries, 6-d" in capsys.readouterr().out
    manifest = load_dataset(data, "mine").manifest
    assert (manifest.query_split, manifest.split_seed) == ("held_out", 3)
    out = tmp_path / "mine.json"
    bench = ["bench", "--preset", "smoke", "--dataset", "mine", "--data-dir", str(data)]
    assert main([*bench, "--out", str(out)]) == 0
    assert str(tmp_path) not in out.read_text()


def test_data_import_file_reports_a_bad_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "vectors.csv").write_text("1,2\n")

    code = main(["data", "import", "file", str(tmp_path / "vectors.csv"), "--name", "x"])

    assert code == 2
    assert "unsupported file type" in capsys.readouterr().err


def test_data_import_file_rejects_n_queries_for_an_hdf5_file(
    tmp_path: Path, ann_file: Callable[..., AnnBenchmarksFile], capsys: pytest.CaptureFixture[str]
) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    data = str(tmp_path / "data")
    tiny = str(tmp_path / "tiny.hdf5")

    code = main(
        ["data", "import", "file", tiny, "--name", "tiny", "--n-queries", "3", "--data-dir", data]
    )

    assert code == 2
    assert "has its own queries" in capsys.readouterr().err


def test_data_import_s3vectors_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    index = {"vectorBucketName": "my-bucket", "indexName": "my-index"}
    rows = np.random.default_rng(1).standard_normal((30, 4))
    client = boto3.session.Session().client(
        "s3vectors", region_name="eu-west-1", aws_access_key_id="t", aws_secret_access_key="t"
    )
    stub = Stubber(client)
    arn = "arn:aws:s3vectors:eu-west-1:000000000000:bucket/my-bucket/index/my-index"
    stub.add_response(
        "get_index",
        {
            "index": {
                **index,
                "indexArn": arn,
                "creationTime": datetime(2026, 1, 1, tzinfo=UTC),
                "dataType": "float32",
                "dimension": 4,
                "distanceMetric": "cosine",
            }
        },
        index,
    )
    vectors = [
        {"key": f"k{i:02d}", "data": {"float32": list(map(float, r))}} for i, r in enumerate(rows)
    ]
    stub.add_response(
        "list_vectors",
        {"vectors": vectors},
        {**index, "returnData": True, "returnMetadata": False, "maxResults": 1000},
    )
    monkeypatch.setattr(
        "vecbench.cli.import_s3vectors", lambda **kwargs: import_s3vectors(**kwargs, client=client)
    )

    with stub:
        code = main(
            [
                *("data", "import", "s3vectors", "--bucket", "my-bucket", "--index", "my-index"),
                *("--region", "eu-west-1", "--name", "from-s3", "--n-queries", "5"),
                *("--data-dir", str(tmp_path)),
            ]
        )

    assert code == 0
    out = capsys.readouterr().out
    assert "imported from-s3: 25 base vectors, 5 queries, 4-d (queries held out with seed 0)" in out
    assert (
        load_dataset(tmp_path, "from-s3").manifest.source.origin == "s3vectors://my-bucket/my-index"
    )


def test_data_import_s3vectors_without_the_extra_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "botocore.exceptions", None)

    code = main(
        [
            *("data", "import", "s3vectors", "--bucket", "my-bucket", "--index", "my-index"),
            *("--name", "x", "--data-dir", str(tmp_path)),
        ]
    )

    assert code == 2
    assert "uv sync --extra s3vectors" in capsys.readouterr().err


def test_data_import_qdrant_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs", vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT)
    )
    rows = np.random.default_rng(2).standard_normal((20, 3))
    client.upsert(
        "docs",
        points=[models.PointStruct(id=i, vector=list(map(float, r))) for i, r in enumerate(rows)],
    )
    monkeypatch.setattr(
        "vecbench.cli.import_qdrant", lambda **kwargs: import_qdrant(**kwargs, client=client)
    )

    code = main(
        [
            *("data", "import", "qdrant", "--collection", "docs", "--name", "from-qdrant"),
            *("--n-queries", "4", "--data-dir", str(tmp_path)),
        ]
    )

    assert code == 0
    captured = capsys.readouterr()
    assert "imported from-qdrant: 16 base vectors, 4 queries, 3-d" in captured.out
    assert "uses Dot distance" in captured.err
    origin = load_dataset(tmp_path, "from-qdrant").manifest.source.origin
    assert origin == "http://localhost:6333/collections/docs"


def test_data_import_qdrant_takes_no_api_key_on_the_command_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["data", "import", "qdrant", "--collection", "docs", "--name", "x", "--api-key", "k"])

    assert exit_info.value.code == 2
    assert "unrecognized arguments: --api-key k" in capsys.readouterr().err


def test_data_import_qdrant_without_the_extra_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "qdrant_client.http.exceptions", None)

    code = main(
        [
            "data",
            "import",
            "qdrant",
            "--collection",
            "docs",
            "--name",
            "x",
            "--data-dir",
            str(tmp_path),
        ]
    )

    assert code == 2
    assert "uv sync --extra qdrant" in capsys.readouterr().err
