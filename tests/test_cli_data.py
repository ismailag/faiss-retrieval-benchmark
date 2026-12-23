import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import boto3
import numpy as np
import pytest
from botocore.stub import Stubber
from qdrant_client import QdrantClient, models

from vecbench.cli import main
from vecbench.databases import import_qdrant, import_s3vectors
from vecbench.datasets import make_dataset
from vecbench.sources import ANN_BENCHMARKS, AnnBenchmarksFile
from vecbench.store import load_dataset, read_passages

AnnFileWriter = Callable[..., AnnBenchmarksFile]
"""The ``ann_file`` fixture (tests/conftest.py)."""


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
        {
            "key": f"k{i:02d}",
            "data": {"float32": list(map(float, r))},
            "metadata": {"chunk": f"text {i}"},
        }
        for i, r in enumerate(rows)
    ]
    stub.add_response(
        "list_vectors",
        {"vectors": vectors},
        {**index, "returnData": True, "returnMetadata": True, "maxResults": 1000},
    )
    monkeypatch.setattr(
        "vecbench.cli.import_s3vectors", lambda **kwargs: import_s3vectors(**kwargs, client=client)
    )

    with stub:
        code = main(
            [
                *("data", "import", "s3vectors", "--bucket", "my-bucket", "--index", "my-index"),
                *("--region", "eu-west-1", "--name", "from-s3", "--n-queries", "5"),
                *("--text-key", "chunk"),
                *("--data-dir", str(tmp_path)),
            ]
        )

    assert code == 0
    out = capsys.readouterr().out
    assert "imported from-s3: 25 base vectors, 5 queries, 4-d (queries held out with seed 0)" in out
    assert "text kept from the field 'chunk' (0 vectors have none)" in out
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


def test_data_import_qdrant_keeps_the_text_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
    )
    rows = np.random.default_rng(2).standard_normal((20, 3))
    client.upsert(
        "docs",
        points=[
            models.PointStruct(
                id=i, vector=list(map(float, r)), payload={"body": f"text {i}"} if i else {}
            )
            for i, r in enumerate(rows)
        ],
    )
    monkeypatch.setattr(
        "vecbench.cli.import_qdrant", lambda **kwargs: import_qdrant(**kwargs, client=client)
    )

    code = main(
        [
            *("data", "import", "qdrant", "--collection", "docs", "--name", "with-text"),
            *("--text-field", "body", "--n-queries", "4", "--data-dir", str(tmp_path)),
        ]
    )

    assert code == 0
    assert "text kept from the field 'body' (1 vector has none)" in capsys.readouterr().out
    passages = read_passages(tmp_path, "with-text", range(20))
    assert passages is not None
    assert sorted(p.text or "" for p in passages) == sorted(
        ["", *(f"text {i}" for i in range(1, 20))]
    )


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
