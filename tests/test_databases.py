import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import boto3
import httpx
import numpy as np
import pytest
from botocore.stub import Stubber
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from vecbench.databases import (
    describe_qdrant_collection,
    describe_s3vectors_index,
    import_qdrant,
    import_s3vectors,
    list_qdrant_collections,
    list_s3vectors_buckets,
    list_s3vectors_indexes,
)
from vecbench.sources import SourceError, held_out_split
from vecbench.store import Source, SourceHnsw, load_dataset, read_manifest, read_passages


def _rows(n: int, dim: int = 4) -> np.ndarray:
    return np.random.default_rng(3).standard_normal((n, dim)).astype(np.float32)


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


def _page_with(metadata: list[dict[str, Any]], rows: np.ndarray) -> dict[str, Any]:
    page = _page(rows, [f"k{i}" for i in range(len(rows))])
    for vector, fields in zip(page["vectors"], metadata, strict=True):
        vector["metadata"] = fields
    return page


def test_s3vectors_text_follows_its_vector_through_the_sort_and_the_split(tmp_path: Path) -> None:
    rows = _rows(30)
    keys = [f"v{i:02d}" for i in range(30)]
    arrival = np.random.default_rng(0).permutation(30)
    page = _page(rows[arrival], [keys[i] for i in arrival])
    for i, vector in zip(arrival, page["vectors"], strict=True):
        vector["metadata"] = {} if i == 3 else {"body": f"text {i}", "secret": "s3cret"}
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(), S3_INDEX)
    stub.add_response("list_vectors", page, {**S3_LIST, "returnMetadata": True})

    with stub:
        manifest = _import_s3(client, tmp_path, text_key="body")

    assert (manifest.text.field, manifest.text.missing) == ("body", 1)
    stored = load_dataset(tmp_path, "s3")
    passages = read_passages(tmp_path, "s3", range(30))
    assert passages is not None
    for vector, passage in zip([*stored.base, *stored.queries], passages, strict=True):
        row = keys.index(str(passage.id))
        assert np.array_equal(vector, rows[row])
        assert passage.text == (None if row == 3 else f"text {row}")
    # Only the chosen key is kept.
    assert "s3cret" not in (tmp_path / "s3" / "text.jsonl").read_text()


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (
            [{"title": "a", "body": "b"}] * 10,
            r"no vector .* 'text'.*the first vector has: body, title",
        ),
        ([{}] * 10, r"no vector .* 'text'.*the first vector has: no metadata"),
        (
            [{"text": "ok"}] * 9 + [{"text": ["s3cret"]}],
            r"vector 'k9': .*'text' holds a list, not text",
        ),
    ],
    ids=["another key", "no metadata", "not text"],
)
def test_s3vectors_rejects_a_text_key_without_text(
    tmp_path: Path, metadata: list[dict[str, Any]], message: str
) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(), S3_INDEX)
    stub.add_response(
        "list_vectors", _page_with(metadata, _rows(10)), {**S3_LIST, "returnMetadata": True}
    )

    with stub, pytest.raises(SourceError, match=message) as error:
        _import_s3(client, tmp_path, text_key="text")

    assert "s3cret" not in str(error.value)
    assert not (tmp_path / "s3").exists()


def test_s3vectors_takes_the_profile_and_region_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(), S3_INDEX)
    stub.add_response("list_vectors", _page(_rows(10), [f"k{i}" for i in range(10)]), S3_LIST)
    opened: dict[str, Any] = {}

    class Session:
        def __init__(self, **kwargs: Any) -> None:
            opened.update(kwargs)

        def client(self, service: str, **_: Any) -> Any:
            opened["service"] = service
            return client

    monkeypatch.setattr("boto3.session.Session", Session)

    with stub:
        manifest = _import_s3(None, tmp_path, region="eu-west-1", profile="team")

    assert opened == {"profile_name": "team", "region_name": "eu-west-1", "service": "s3vectors"}
    assert "team" not in manifest.model_dump_json()


def test_s3vectors_reports_an_unknown_profile_or_a_missing_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")  # no request to the metadata service
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))

    with pytest.raises(SourceError, match=r"profile \(absent\) could not be found"):
        _import_s3(None, tmp_path, profile="absent")
    with pytest.raises(SourceError, match="must specify a region"):
        _import_s3(None, tmp_path, region=None)


# --- Qdrant ----------------------------------------------------------------------------------

QDRANT_URL = "http://qdrant.example:6333"


def _qdrant(
    rows: np.ndarray,
    ids: list[int | str],
    *,
    named: dict[str, int] | None = None,
    payloads: list[dict[str, Any]] | None = None,
) -> Any:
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
        points=[
            models.PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads or [{} for _ in ids], strict=True)
        ],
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


def test_qdrant_holds_out_the_default_sample_without_split_options(tmp_path: Path) -> None:
    client = _qdrant(_rows(40), list(range(40)))

    manifest = import_qdrant(
        url=QDRANT_URL, collection="docs", vector_name=None, root=tmp_path, name="q", client=client
    )

    # A fifth: 1,000 queries would be more vectors than this small collection has.
    assert (manifest.n_base, manifest.n_queries, manifest.split_seed) == (32, 8, 0)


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


def test_qdrant_text_follows_its_vector_through_the_sort_and_the_split(tmp_path: Path) -> None:
    rows = _rows(30)
    shuffled = [int(i) for i in np.random.default_rng(0).permutation(30)]
    payloads = [{} if i == 3 else {"body": f"text {i}", "secret": "s3cret"} for i in shuffled]
    client = _qdrant(rows[shuffled], list(shuffled), payloads=payloads)

    manifest = _import_q(client, tmp_path, text_field="body")

    assert (manifest.text.field, manifest.text.missing) == ("body", 1)
    stored = load_dataset(tmp_path, "q")
    passages = read_passages(tmp_path, "q", range(30))
    assert passages is not None
    for vector, passage in zip([*stored.base, *stored.queries], passages, strict=True):
        assert np.array_equal(vector, rows[int(passage.id)])
        assert passage.text == (None if passage.id == 3 else f"text {passage.id}")
    # Only the chosen field is kept.
    assert "s3cret" not in (tmp_path / "q" / "text.jsonl").read_text()


def test_qdrant_reads_no_payload_without_a_text_field(tmp_path: Path) -> None:
    client = _qdrant(_rows(10), list(range(10)), payloads=[{"body": "private"}] * 10)

    manifest = _import_q(client, tmp_path)

    assert manifest.text is None
    assert not (tmp_path / "q" / "text.jsonl").exists()


def test_qdrant_text_field_that_no_point_has_names_the_fields_there_are(tmp_path: Path) -> None:
    client = _qdrant(_rows(10), list(range(10)), payloads=[{"title": "a", "body": "b"}] * 10)

    with pytest.raises(SourceError, match=r"no point .* 'text'.*the first point has: body, title"):
        _import_q(client, tmp_path, text_field="text")

    assert not (tmp_path / "q").exists()


def test_qdrant_text_field_must_hold_text(tmp_path: Path) -> None:
    payloads: list[dict[str, Any]] = [{"body": "ok"}] * 9 + [{"body": ["s3cret"]}]
    client = _qdrant(_rows(10), list(range(10)), payloads=payloads)

    with pytest.raises(SourceError, match=r"point 9: .*'body' holds a list, not text") as error:
        _import_q(client, tmp_path, text_field="body")

    assert "s3cret" not in str(error.value)


@pytest.mark.parametrize("vectors", [None, {}], ids=["none", "empty"])
@pytest.mark.parametrize("vector_name", [None, "text"])
def test_qdrant_names_a_collection_without_dense_vectors(
    tmp_path: Path, vectors: dict[str, Any] | None, vector_name: str | None
) -> None:
    class NoDense:
        def get_collection(self, name: str) -> Any:
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    with pytest.raises(SourceError, match="has no dense vectors"):
        _import_q(NoDense(), tmp_path, vector_name=vector_name)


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


# --- what a source holds ---------------------------------------------------------------------


def test_qdrant_lists_its_collections() -> None:
    client = _qdrant(_rows(3), [1, 2, 3])
    client.create_collection(
        "a-second", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )

    assert list_qdrant_collections(url=QDRANT_URL, client=client) == ["a-second", "docs"]


def test_qdrant_describes_a_collection_without_its_texts() -> None:
    payloads = [
        {"title": f"T{i}", "body": f"a private text, number {i}", "page": i, "tags": ["s3cret"]}
        for i in range(10)
    ]
    client = _qdrant(_rows(10), list(range(10)), payloads=payloads)

    found = describe_qdrant_collection(url=QDRANT_URL, collection="docs", client=client)

    assert (found.name, found.n_points) == ("docs", 10)
    assert [(v.name, v.dim, v.distance) for v in found.vectors] == [(None, 4, "Dot")]
    # Only fields that hold text, the longest text first: it is most likely the passage.
    assert found.text_fields == ["body", "title"]
    assert "private" not in repr(found)
    assert "s3cret" not in repr(found)


def test_qdrant_describes_every_vector_that_can_be_imported() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        "docs",
        vectors_config={
            "text": models.VectorParams(
                size=4,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=32),
            ),
            "title": models.VectorParams(size=2, distance=models.Distance.DOT),
            "tokens": models.VectorParams(
                size=2,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        },
    )

    found = describe_qdrant_collection(url=QDRANT_URL, collection="docs", client=client)

    assert [(v.name, v.dim) for v in found.vectors] == [("text", 4), ("title", 2)]
    # The vector's own setting wins over the collection's.
    assert [v.hnsw for v in found.vectors] == [
        SourceHnsw(m=32, ef_construction=100),
        SourceHnsw(m=16, ef_construction=100),
    ]
    assert found.text_fields == []


def test_qdrant_names_a_missing_collection() -> None:
    with pytest.raises(SourceError, match=r"cannot read .*collections/absent"):
        describe_qdrant_collection(
            url=QDRANT_URL, collection="absent", client=QdrantClient(":memory:")
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://user:s3cret@qdrant.example:6333",
        "http://s3cret@qdrant.example:6333",
        "https://qdrant.example/?api-key=s3cret",
        "https://qdrant.example/#s3cret",
        "http://user:s3cret/more@qdrant.example",
        "user:s3cret@localhost:6333",
    ],
)
def test_a_qdrant_url_must_hold_no_secret(tmp_path: Path, url: str) -> None:
    client = _qdrant(_rows(10), list(range(10)))

    for read in (
        lambda: _import_q(client, tmp_path, url=url),
        lambda: list_qdrant_collections(url=url, client=client),
        lambda: describe_qdrant_collection(url=url, collection="docs", client=client),
    ):
        with pytest.raises(SourceError, match="Qdrant URL") as error:
            read()
        assert "s3cret" not in str(error.value)
    assert not (tmp_path / "q").exists()


@pytest.mark.parametrize(
    ("status", "content", "message"),
    [
        (401, b"key s3cret-key is wrong", r"refused the request \(401\)"),
        (500, b'{"status": {"error": "no s3cret-key here"}}', r"500 no \*\*\* here$"),
        (502, b"<html>\ns3cret-key</html>", r"502 Bad Gateway$"),
    ],
)
def test_a_qdrant_error_never_shows_the_key(status: int, content: bytes, message: str) -> None:
    class Echoing:
        def get_collections(self) -> None:
            raise UnexpectedResponse(status, "Bad Gateway", content, httpx.Headers())

    client: Any = Echoing()
    with pytest.raises(SourceError, match=message) as error:
        list_qdrant_collections(url=QDRANT_URL, api_key="s3cret-key", client=client)

    assert "s3cret-key" not in str(error.value)
    assert "\n" not in str(error.value)


def test_qdrant_look_up_uses_the_given_key_or_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys: list[Any] = []

    def fake_client(**kwargs: Any) -> Any:
        keys.append(kwargs["api_key"])
        return _qdrant(_rows(2), [1, 2])

    monkeypatch.setattr("qdrant_client.QdrantClient", fake_client)
    monkeypatch.setenv("QDRANT_API_KEY", "from-environment")

    list_qdrant_collections(url=QDRANT_URL)
    list_qdrant_collections(url=QDRANT_URL, api_key="from-form")

    assert keys == ["from-environment", "from-form"]


def test_qdrant_keeps_the_hnsw_settings_of_its_index(tmp_path: Path) -> None:
    client = _qdrant(_rows(10), list(range(10)))

    manifest = _import_q(client, tmp_path)

    assert manifest.source_hnsw == SourceHnsw(m=16, ef_construction=100)
    assert read_manifest(tmp_path, "q").source_hnsw == manifest.source_hnsw


def test_a_manifest_from_before_the_hnsw_settings_still_loads(tmp_path: Path) -> None:
    _import_q(_qdrant(_rows(10), list(range(10))), tmp_path)
    path = tmp_path / "q" / "manifest.json"
    old = json.loads(path.read_text())
    del old["source_hnsw"]
    path.write_text(json.dumps(old))

    assert read_manifest(tmp_path, "q").source_hnsw is None


def _s3_times() -> dict[str, Any]:
    return {"creationTime": datetime(2026, 1, 1, tzinfo=UTC)}


def test_s3vectors_lists_every_bucket_and_index() -> None:
    client = _s3_client()
    stub = Stubber(client)

    def bucket(name: str) -> dict[str, Any]:
        arn = f"arn:aws:s3vectors:us-east-1:000000000000:bucket/{name}"
        return {"vectorBucketName": name, "vectorBucketArn": arn, **_s3_times()}

    stub.add_response(
        "list_vector_buckets", {"vectorBuckets": [bucket("b-two")], "nextToken": "t"}, {}
    )
    stub.add_response(
        "list_vector_buckets", {"vectorBuckets": [bucket("a-one")]}, {"nextToken": "t"}
    )
    index = _index()["index"]
    stub.add_response(
        "list_indexes",
        {"indexes": [{k: index[k] for k in (*S3_INDEX, "indexArn", "creationTime")}]},
        {"vectorBucketName": "my-bucket"},
    )

    with stub:
        assert list_s3vectors_buckets(client=client) == ["a-one", "b-two"]
        assert list_s3vectors_indexes(bucket="my-bucket", client=client) == ["my-index"]
    stub.assert_no_pending_responses()


def test_s3vectors_describes_an_index_without_its_texts() -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_response("get_index", _index(dim=8), S3_INDEX)
    vectors = [
        {"key": f"k{i}", "metadata": {"source": "f.pdf", "chunk": "a private text " * 5, "page": 3}}
        for i in range(3)
    ]
    stub.add_response(
        "list_vectors", {"vectors": vectors}, {**S3_INDEX, "returnMetadata": True, "maxResults": 20}
    )

    with stub:
        found = describe_s3vectors_index(bucket="my-bucket", index="my-index", client=client)

    assert (found.name, found.dim, found.distance) == ("my-index", 8, "cosine")
    assert found.text_keys == ["chunk", "source"]
    assert "private" not in repr(found)


def test_s3vectors_look_up_reports_a_denied_request() -> None:
    client = _s3_client()
    stub = Stubber(client)
    stub.add_client_error("list_vector_buckets", service_error_code="AccessDeniedException")

    with stub, pytest.raises(SourceError, match="AccessDeniedException"):
        list_s3vectors_buckets(client=client)


def test_a_qdrant_client_that_cannot_start_is_a_source_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(**_: Any) -> None:
        raise PermissionError(13, "Permission denied", "ca.pem")

    monkeypatch.setattr("qdrant_client.QdrantClient", broken)

    with pytest.raises(SourceError, match="Permission denied"):
        list_qdrant_collections(url=QDRANT_URL)
