from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import h5py
import httpx
import numpy as np
import pytest
from botocore.stub import Stubber
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from vecbench.sources import (
    ANN_BENCHMARKS,
    AnnBenchmarksFile,
    SourceError,
    held_out_split,
    import_ann_benchmarks,
    import_file,
    import_qdrant,
    import_s3vectors,
    read_ann_benchmarks,
)
from vecbench.store import Source, load_dataset

AnnFileWriter = Callable[..., AnnBenchmarksFile]
"""The ``ann_file`` fixture (tests/conftest.py)."""


def test_glove_100_is_pinned_by_size_and_hash() -> None:
    glove = ANN_BENCHMARKS["glove-100-angular"]

    assert glove.url == "http://ann-benchmarks.com/glove-100-angular.hdf5"
    assert glove.size_bytes == 485_413_888
    assert glove.sha256 == "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"


def test_read_ann_benchmarks_hdf5(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    path = tmp_path / "tiny.hdf5"
    ann_file(path)

    data = read_ann_benchmarks(path)

    assert data.train.shape == (80, 8)
    assert data.test.shape == (6, 8)
    assert data.neighbors.shape == (6, 20)
    assert data.train.dtype == np.float32


def test_reader_rejects_a_non_angular_file(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    path = tmp_path / "l2.hdf5"
    ann_file(path, distance="euclidean")

    with pytest.raises(ValueError, match="angular"):
        read_ann_benchmarks(path)


def test_reader_rejects_a_file_without_queries(tmp_path: Path) -> None:
    path = tmp_path / "partial.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = "angular"
        f["train"] = np.ones((4, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="test"):
        read_ann_benchmarks(path)


def test_import_from_a_local_file(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5")
    root = tmp_path / "data"

    manifest = import_ann_benchmarks(
        spec, root=root, downloads=tmp_path / "downloads", file=tmp_path / "tiny.hdf5"
    )

    stored = load_dataset(root, "tiny-angular")
    assert (manifest.n_base, manifest.n_queries, manifest.dim) == (80, 6, 8)
    assert manifest.query_split == "source"
    assert manifest.ground_truth_agreement == 1.0
    source = manifest.source
    assert (source.kind, source.origin, source.public) == ("ann-benchmarks", "tiny-angular", True)
    assert (source.url, source.license) == (spec.url, "PDDL-1.0")
    assert np.array_equal(stored.base, read_ann_benchmarks(tmp_path / "tiny.hdf5").train)
    assert not (tmp_path / "downloads").exists()


def test_import_downloads_once_and_reuses_the_download(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    published = tmp_path / "published.hdf5"
    spec = ann_file(published)
    downloads = tmp_path / "downloads"

    import_ann_benchmarks(spec, root=tmp_path / "a", downloads=downloads)
    published.unlink()  # a second download would now fail
    import_ann_benchmarks(spec, root=tmp_path / "b", downloads=downloads)

    assert [p.name for p in downloads.iterdir()] == ["tiny-angular.hdf5"]
    assert load_dataset(tmp_path / "b", "tiny-angular").manifest.n_base == 80


def test_import_rejects_a_download_with_another_hash(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "published.hdf5")
    wrong = AnnBenchmarksFile(**{**vars(spec), "sha256": "0" * 64})
    downloads = tmp_path / "downloads"

    with pytest.raises(SourceError, match=f"SHA-256 {spec.sha256}; expected .* and 0{{64}}"):
        import_ann_benchmarks(wrong, root=tmp_path / "data", downloads=downloads)

    assert list(downloads.iterdir()) == []
    assert not (tmp_path / "data").exists()


def test_import_stops_a_download_larger_than_expected(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "published.hdf5")
    smaller = AnnBenchmarksFile(**{**vars(spec), "size_bytes": spec.size_bytes - 1})
    downloads = tmp_path / "downloads"

    with pytest.raises(ValueError, match="more than the expected"):
        import_ann_benchmarks(smaller, root=tmp_path / "data", downloads=downloads)

    assert list(downloads.iterdir()) == []


def test_import_rejects_a_local_file_with_another_hash(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5")
    other = tmp_path / "other.hdf5"
    ann_file(other, distance="dot")

    with pytest.raises(ValueError, match="SHA-256"):
        import_ann_benchmarks(spec, root=tmp_path / "data", downloads=tmp_path, file=other)

    assert not (tmp_path / "data").exists()


def test_import_rejects_published_neighbors_that_disagree(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5", wrong_neighbors=True)

    with pytest.raises(ValueError, match=r"agree on 0\.000"):
        import_ann_benchmarks(
            spec, root=tmp_path / "data", downloads=tmp_path, file=tmp_path / "tiny.hdf5"
        )

    assert not (tmp_path / "data").exists()


# --- local files and held-out queries --------------------------------------------------------


def _rows(n: int, dim: int = 4) -> np.ndarray:
    return np.random.default_rng(3).standard_normal((n, dim)).astype(np.float32)


def test_held_out_split_is_disjoint_seeded_and_keeps_the_base_order() -> None:
    vectors = _rows(50)

    base, queries = held_out_split(vectors, 10, seed=1)
    again_base, again_queries = held_out_split(vectors, 10, seed=1)
    other_base, _ = held_out_split(vectors, 10, seed=2)

    assert (base.shape, queries.shape) == ((40, 4), (10, 4))
    rows = [row.tobytes() for row in vectors]
    base_rows, query_rows = [r.tobytes() for r in base], [r.tobytes() for r in queries]
    assert set(base_rows).isdisjoint(query_rows)
    assert sorted(base_rows + query_rows) == sorted(rows)
    assert base_rows == [r for r in rows if r in set(base_rows)]  # original order
    assert np.array_equal(base, again_base)
    assert np.array_equal(queries, again_queries)
    assert not np.array_equal(base, other_base)


@pytest.mark.parametrize("n_queries", [0, 50, 51])
def test_held_out_split_needs_rows_on_both_sides(n_queries: int) -> None:
    with pytest.raises(ValueError, match="n_queries must be between 1 and 49"):
        held_out_split(_rows(50), n_queries, seed=0)


def test_held_out_split_needs_a_matrix() -> None:
    with pytest.raises(ValueError, match="2-D"):
        held_out_split(np.ones(50, dtype=np.float32), 5, seed=0)


def test_import_a_npy_file_holds_out_queries(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npy"
    np.save(path, _rows(60))

    manifest = import_file(path, root=tmp_path / "data", name="mine", n_queries=12, seed=5)

    assert (manifest.n_base, manifest.n_queries, manifest.dim) == (48, 12, 4)
    assert (manifest.query_split, manifest.split_seed) == ("held_out", 5)
    assert (manifest.source.kind, manifest.source.public) == ("file", False)
    assert manifest.ground_truth_agreement is None
    expected_base, expected_queries = held_out_split(_rows(60), 12, seed=5)
    stored = load_dataset(tmp_path / "data", "mine")
    assert np.array_equal(stored.base, expected_base)
    assert np.array_equal(stored.queries, expected_queries)


def test_import_an_hdf5_file_uses_its_own_split(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    manifest = import_file(tmp_path / "tiny.hdf5", root=tmp_path / "data", name="tiny")

    assert (manifest.n_base, manifest.n_queries) == (80, 6)
    assert (manifest.query_split, manifest.split_seed) == ("source", None)
    assert manifest.ground_truth_agreement == 1.0


@pytest.mark.parametrize(("n_queries", "seed"), [(3, None), (None, 0)])
def test_import_file_rejects_held_out_options_for_an_hdf5_file(
    tmp_path: Path, ann_file: AnnFileWriter, n_queries: int | None, seed: int | None
) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    with pytest.raises(ValueError, match="has its own queries"):
        import_file(
            tmp_path / "tiny.hdf5",
            root=tmp_path / "data",
            name="tiny",
            n_queries=n_queries,
            seed=seed,
        )

    assert not (tmp_path / "data").exists()


def test_import_a_npy_file_holds_out_the_default_sample(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npy"
    np.save(path, _rows(1_050))

    manifest = import_file(path, root=tmp_path / "data", name="mine")

    assert (manifest.n_base, manifest.n_queries, manifest.split_seed) == (50, 1_000, 0)


def test_import_file_reports_progress(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    ann_file(tmp_path / "tiny.hdf5")
    messages: list[str] = []

    import_file(
        tmp_path / "tiny.hdf5", root=tmp_path / "data", name="tiny", progress=messages.append
    )

    assert any("comparing FAISS exact search" in m for m in messages)
    assert any("writing the stored dataset 'tiny'" in m for m in messages)


def test_import_file_refuses_a_pickled_npy(tmp_path: Path) -> None:
    path = tmp_path / "objects.npy"
    np.save(path, np.empty(10, dtype=object), allow_pickle=True)

    with pytest.raises(ValueError, match="allow_pickle"):
        import_file(path, root=tmp_path / "data", name="x", n_queries=2, seed=0)

    assert not (tmp_path / "data").exists()


def test_import_file_rejects_other_file_types(tmp_path: Path) -> None:
    path = tmp_path / "vectors.csv"
    path.write_text("1,2\n")

    with pytest.raises(ValueError, match=r"unsupported file type '\.csv'"):
        import_file(path, root=tmp_path / "data", name="x", n_queries=1, seed=0)


# --- Amazon S3 Vectors -----------------------------------------------------------------------

S3_INDEX = {"vectorBucketName": "my-bucket", "indexName": "my-index"}
S3_LIST = {**S3_INDEX, "returnData": True, "returnMetadata": False, "maxResults": 1000}


def _s3_client() -> Any:
    # Test credentials: boto3 never searches the real credential chain or the metadata service.
    return boto3.session.Session().client(
        "s3vectors",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


def _index(dim: int = 4, metric: str = "cosine") -> dict[str, Any]:
    return {
        "index": {
            **S3_INDEX,
            "indexArn": "arn:aws:s3vectors:us-east-1:000000000000:bucket/my-bucket/index/my-index",
            "creationTime": datetime(2026, 1, 1, tzinfo=UTC),
            "dataType": "float32",
            "dimension": dim,
            "distanceMetric": metric,
        }
    }


def _page(rows: np.ndarray, keys: list[str], token: str | None = None) -> dict[str, Any]:
    vectors = [
        {"key": key, "data": {"float32": [float(v) for v in row]}}
        for key, row in zip(keys, rows, strict=True)
    ]
    return {"vectors": vectors, **({"nextToken": token} if token else {})}


def _import_s3(client: Any, root: Path, **changes: Any) -> Any:
    args: dict[str, Any] = {
        "bucket": "my-bucket",
        "index": "my-index",
        "region": "us-east-1",
        "root": root,
        "name": "s3",
        "n_queries": 5,
        "seed": 2,
        "client": client,
    }
    return import_s3vectors(**(args | changes))


def test_s3vectors_reads_every_page_and_orders_vectors_by_key(tmp_path: Path) -> None:
    rows = _rows(30)
    keys = [f"v{i:03d}" for i in range(30)]
    arrival = np.random.default_rng(0).permutation(30)
    first, second = arrival[:20], arrival[20:]
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(), S3_INDEX)
    stub.add_response("list_vectors", _page(rows[first], [keys[i] for i in first], "t1"), S3_LIST)
    stub.add_response(
        "list_vectors",
        _page(rows[second], [keys[i] for i in second]),
        {**S3_LIST, "nextToken": "t1"},
    )

    with stub:
        manifest = _import_s3(client, tmp_path)

    stub.assert_no_pending_responses()
    expected_base, expected_queries = held_out_split(rows, 5, seed=2)
    stored = load_dataset(tmp_path, "s3")
    assert np.array_equal(stored.base, expected_base)
    assert np.array_equal(stored.queries, expected_queries)
    assert (manifest.query_split, manifest.split_seed) == ("held_out", 2)
    assert manifest.source == Source(
        kind="s3vectors", origin="s3vectors://my-bucket/my-index", public=False
    )


def test_s3vectors_rejects_a_vector_of_another_dimension(tmp_path: Path) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(dim=5), S3_INDEX)
    stub.add_response("list_vectors", _page(_rows(3), ["a", "b", "c"]), S3_LIST)

    with stub, pytest.raises(SourceError, match="vector 'a' has 4 values; the index has 5"):
        _import_s3(client, tmp_path)

    assert not (tmp_path / "s3").exists()


def test_s3vectors_rejects_an_empty_index(tmp_path: Path) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(), S3_INDEX)
    stub.add_response("list_vectors", {"vectors": []}, S3_LIST)

    with stub, pytest.raises(SourceError, match="holds no vectors"):
        _import_s3(client, tmp_path)


def test_s3vectors_reports_a_denied_request(tmp_path: Path) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_client_error(
        "get_index",
        service_error_code="AccessDeniedException",
        service_message="not allowed",
        http_status_code=403,
        expected_params=S3_INDEX,
    )

    with stub, pytest.raises(SourceError, match="AccessDeniedException"):
        _import_s3(client, tmp_path)


def test_s3vectors_without_credentials_names_where_boto3_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")  # no request to the metadata service
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("BOTO_CONFIG", str(tmp_path / "no-boto-config"))
    client = boto3.session.Session().client("s3vectors", region_name="us-east-1")

    with pytest.raises(SourceError, match="no AWS credentials found"):
        _import_s3(client, tmp_path)


def test_s3vectors_notes_an_index_that_is_not_cosine(tmp_path: Path) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(metric="euclidean"), S3_INDEX)
    stub.add_response("list_vectors", _page(_rows(10), [f"k{i}" for i in range(10)]), S3_LIST)
    notes: list[str] = []

    with stub:
        _import_s3(client, tmp_path, progress=notes.append)

    assert any("euclidean" in note and "cosine" in note for note in notes)


# --- Qdrant ----------------------------------------------------------------------------------

QDRANT_URL = "http://qdrant.example:6333"


def _qdrant(rows: np.ndarray, ids: list[int | str], *, named: dict[str, int] | None = None) -> Any:
    """An in-memory Qdrant client with collection "docs". DOT distance stores the vectors as
    given; COSINE would store them normalized."""
    client = QdrantClient(":memory:")
    if named is None:
        config: Any = models.VectorParams(size=rows.shape[1], distance=models.Distance.DOT)
        vectors: list[Any] = [list(map(float, row)) for row in rows]
    else:
        config = {
            name: models.VectorParams(size=size, distance=models.Distance.DOT)
            for name, size in named.items()
        }
        vectors = [
            {name: list(map(float, row[:size])) for name, size in named.items()} for row in rows
        ]
    client.create_collection("docs", vectors_config=config)
    client.upsert(
        "docs",
        points=[models.PointStruct(id=i, vector=v) for i, v in zip(ids, vectors, strict=True)],
    )
    return client


def _import_q(client: Any, root: Path, **changes: Any) -> Any:
    args: dict[str, Any] = {
        "url": QDRANT_URL,
        "collection": "docs",
        "vector_name": None,
        "root": root,
        "name": "q",
        "n_queries": 4,
        "seed": 1,
        "client": client,
        "page_size": 7,
    }
    return import_qdrant(**(args | changes))


def test_qdrant_reads_every_page_and_orders_points_by_id(tmp_path: Path) -> None:
    rows = _rows(30)
    shuffled = np.random.default_rng(0).permutation(30)
    client = _qdrant(rows[shuffled], [int(i) for i in shuffled])

    manifest = _import_q(client, tmp_path)

    expected_base, expected_queries = held_out_split(rows, 4, seed=1)
    stored = load_dataset(tmp_path, "q")
    assert np.array_equal(stored.base, expected_base)
    assert np.array_equal(stored.queries, expected_queries)
    assert (manifest.source.kind, manifest.source.public) == ("qdrant", False)
    assert manifest.source.origin == f"{QDRANT_URL}/collections/docs"


def test_qdrant_orders_numeric_ids_before_uuids(tmp_path: Path) -> None:
    rows = _rows(12)
    uuids = [f"00000000-0000-0000-0000-00000000000{i}" for i in range(6)]
    # Rows 0-5 get the UUIDs in reverse order, rows 6-11 get the integer ids 5, 3, 1, 4, 2, 0.
    client = _qdrant(rows, [*uuids[::-1], 5, 3, 1, 4, 2, 0])

    _import_q(client, tmp_path, n_queries=2)

    # Integer ids 0-5 first (rows 11, 8, 10, 7, 9, 6), then the UUIDs in order (rows 5 to 0).
    by_id = rows[[11, 8, 10, 7, 9, 6, 5, 4, 3, 2, 1, 0]]
    base, queries = held_out_split(by_id, 2, seed=1)
    stored = load_dataset(tmp_path, "q")
    assert np.array_equal(stored.base, base)
    assert np.array_equal(stored.queries, queries)


def test_qdrant_named_vectors_need_a_vector_name(tmp_path: Path) -> None:
    client = _qdrant(_rows(10), list(range(10)), named={"text": 4, "title": 2})

    with pytest.raises(SourceError, match=r"named vectors \(text, title\); choose one"):
        _import_q(client, tmp_path)


def test_qdrant_reads_the_named_vector(tmp_path: Path) -> None:
    rows = _rows(10)
    client = _qdrant(rows, list(range(10)), named={"text": 4, "title": 2})

    manifest = _import_q(client, tmp_path, vector_name="title", n_queries=2)

    assert manifest.dim == 2
    assert manifest.source.origin == f"{QDRANT_URL}/collections/docs#title"
    base, _ = held_out_split(rows[:, :2], 2, seed=1)
    assert np.array_equal(load_dataset(tmp_path, "q").base, base)


@pytest.mark.parametrize(
    ("named", "vector_name", "message"),
    [
        ({"text": 4}, "body", "no vector named 'body'"),
        (None, "text", "one unnamed vector; leave out --vector-name"),
    ],
)
def test_qdrant_rejects_a_wrong_vector_name(
    tmp_path: Path, named: dict[str, int] | None, vector_name: str, message: str
) -> None:
    client = _qdrant(_rows(10), list(range(10)), named=named)

    with pytest.raises(SourceError, match=message):
        _import_q(client, tmp_path, vector_name=vector_name)


def test_qdrant_rejects_multivectors(tmp_path: Path) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs",
        vectors_config=models.VectorParams(
            size=2,
            distance=models.Distance.COSINE,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
        ),
    )

    with pytest.raises(SourceError, match="multivectors"):
        _import_q(client, tmp_path)


def test_qdrant_rejects_an_empty_or_missing_collection(tmp_path: Path) -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
    )

    with pytest.raises(SourceError, match="holds no points"):
        _import_q(client, tmp_path)
    with pytest.raises(SourceError, match="cannot read"):
        _import_q(client, tmp_path, collection="absent")


@pytest.mark.parametrize("status", [401, 403])
def test_qdrant_names_the_api_key_when_the_server_refuses(tmp_path: Path, status: int) -> None:
    class Refusing:
        def get_collection(self, name: str) -> None:
            raise UnexpectedResponse(status, "Unauthorized", b"", httpx.Headers())

    with pytest.raises(SourceError, match=f"refused the request \\({status}\\).*QDRANT_API_KEY"):
        _import_q(Refusing(), tmp_path)


def test_qdrant_takes_the_api_key_from_the_environment_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> Any:
        created.update(kwargs)
        return _qdrant(_rows(10), list(range(10)))

    monkeypatch.setattr("qdrant_client.QdrantClient", fake_client)
    monkeypatch.setenv("QDRANT_API_KEY", "s3cret-key")

    manifest = _import_q(None, tmp_path)

    assert created["url"] == QDRANT_URL
    assert created["api_key"] == "s3cret-key"
    assert "s3cret-key" not in manifest.model_dump_json()
