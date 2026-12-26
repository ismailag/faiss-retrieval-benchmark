"""Importers for vector databases: Amazon S3 Vectors and Qdrant.

Their vectors are read once, sorted by key or point id so that the same content always gives the
same stored dataset, and a seeded sample is held out as queries
(``vecbench.sources.held_out_split``). Their client libraries are optional extras, imported only
when a source is opened.

The ``list_`` and ``describe_`` functions say what a source holds, so that a user can pick from
lists. They return names, sizes and settings, never a text or a vector.

``search_qdrant`` sends a search to the source itself, for the live test (``vecbench.live``).
Nothing here writes to a source, and its own search is never timed.
"""

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from vecbench.sources import (
    DEFAULT_SPLIT_SEED,
    Progress,
    SourceError,
    write_held_out,
)
from vecbench.store import Manifest, Passage, Source, SourceHnsw

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import HnswConfig, QueryResponse, VectorParams, VectorsConfig

DESCRIBED_ITEMS = 20
"""Points or vectors whose field names a description of the source is read from."""
LOOK_UP_TIMEOUT_S = 10
"""A user waits for a look-up; an import may wait longer for a page of vectors."""
S3VECTORS_PAGE = 1000
"""ListVectors page size: the largest the API accepts."""
_NO_AWS_CREDENTIALS = (
    "no AWS credentials found. boto3 looks for them in the environment "
    "(AWS_ACCESS_KEY_ID, AWS_PROFILE), in ~/.aws/credentials and ~/.aws/config (profiles, SSO) "
    "and in instance or container roles"
)


def _text_of(item: str, fields: dict[str, Any] | None, field: str) -> str | None:
    """The text in one field of an item's payload or metadata, or None if it has no such field."""
    text = (fields or {}).get(field)
    if text is not None and not isinstance(text, str):
        raise SourceError(f"{item}: the field {field!r} holds a {type(text).__name__}, not text")
    return text


def _text_fields(items: Iterable[dict[str, Any] | None]) -> list[str]:
    """The names of the fields that hold text, the longest text first: most likely the passage."""
    lengths: dict[str, int] = {}
    for fields in items:
        for name, value in (fields or {}).items():
            if isinstance(value, str):
                lengths[name] = lengths.get(name, 0) + len(value)
    return sorted(lengths, key=lambda name: (-lengths[name], name))


def _note_metric(metric: str, origin: str, progress: Progress) -> None:
    if metric.lower() != "cosine":
        progress(
            f"note: {origin} uses {metric} distance; the benchmark measures cosine similarity "
            "on the normalized vectors"
        )


@contextmanager
def _s3vectors(
    origin: str, *, region: str | None, profile: str | None, client: Any, look_up: bool = False
) -> Iterator[Any]:
    """An S3 Vectors client, or ``client`` if given. Its errors become a ``SourceError``."""
    try:
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError as error:
        raise SourceError(
            "the s3vectors extra is not installed: run `uv sync --extra s3vectors`"
        ) from error
    try:
        if client is None:
            import boto3
            from botocore.config import Config

            quick = Config(
                connect_timeout=LOOK_UP_TIMEOUT_S,
                read_timeout=LOOK_UP_TIMEOUT_S,
                retries={"total_max_attempts": 2},
            )
            session = boto3.session.Session(profile_name=profile, region_name=region)
            client = session.client("s3vectors", config=quick if look_up else None)
        yield client
    except NoCredentialsError as error:
        raise SourceError(_NO_AWS_CREDENTIALS) from error
    except (BotoCoreError, ClientError) as error:
        raise SourceError(f"cannot read {origin}: {error}") from error


def list_s3vectors_buckets(
    *, region: str | None = None, profile: str | None = None, client: Any = None
) -> list[str]:
    """The names of the vector buckets in the region. Needs ``s3vectors:ListVectorBuckets``."""
    with _s3vectors(
        "the vector buckets", region=region, profile=profile, client=client, look_up=True
    ) as s3:
        pages = s3.get_paginator("list_vector_buckets").paginate()
        return sorted(b["vectorBucketName"] for page in pages for b in page["vectorBuckets"])


def list_s3vectors_indexes(
    *, bucket: str, region: str | None = None, profile: str | None = None, client: Any = None
) -> list[str]:
    """The names of the indexes in a vector bucket. Needs ``s3vectors:ListIndexes``."""
    with _s3vectors(
        f"s3vectors://{bucket}", region=region, profile=profile, client=client, look_up=True
    ) as s3:
        pages = s3.get_paginator("list_indexes").paginate(vectorBucketName=bucket)
        return sorted(i["indexName"] for page in pages for i in page["indexes"])


@dataclass(frozen=True)
class S3VectorsIndex:
    """What an S3 Vectors index holds. The service does not tell the number of vectors."""

    name: str
    dim: int
    distance: str
    text_keys: list[str]
    """Metadata keys that hold text in the first vectors, the longest text first."""


def describe_s3vectors_index(
    *,
    bucket: str,
    index: str,
    region: str | None = None,
    profile: str | None = None,
    client: Any = None,
) -> S3VectorsIndex:
    """One index, with the metadata keys of its first vectors. Needs the import's permissions."""
    with _s3vectors(
        f"s3vectors://{bucket}/{index}",
        region=region,
        profile=profile,
        client=client,
        look_up=True,
    ) as s3:
        info = s3.get_index(vectorBucketName=bucket, indexName=index)["index"]
        first = s3.list_vectors(
            vectorBucketName=bucket,
            indexName=index,
            returnMetadata=True,
            maxResults=DESCRIBED_ITEMS,
        )
        return S3VectorsIndex(
            name=index,
            dim=int(info["dimension"]),
            distance=str(info["distanceMetric"]),
            text_keys=_text_fields(vector.get("metadata") for vector in first["vectors"]),
        )


def import_s3vectors(
    *,
    bucket: str,
    index: str,
    region: str | None,
    profile: str | None = None,
    text_key: str | None = None,
    root: Path,
    name: str,
    n_queries: int | None = None,
    seed: int = DEFAULT_SPLIT_SEED,
    progress: Progress = lambda _: None,
    client: Any = None,
) -> Manifest:
    """Import every vector of an Amazon S3 Vectors index as the stored dataset ``name``.

    Reads the index with GetIndex and ListVectors (``returnData``), so the credentials need
    ``s3vectors:GetIndex``, ``s3vectors:ListVectors`` and ``s3vectors:GetVectors``. boto3
    finds them the usual way, or in the AWS profile ``profile``; they are never stored or
    printed. ``client`` replaces the boto3 client, for tests.

    ``text_key`` names the metadata key that holds each vector's text. The import then keeps that
    text and the vector's key beside the vectors. No other metadata is stored, and without
    ``text_key`` no metadata is read.
    """
    origin = f"s3vectors://{bucket}/{index}"
    with _s3vectors(origin, region=region, profile=profile, client=client) as s3:
        info = s3.get_index(vectorBucketName=bucket, indexName=index)["index"]
        dim, metric = int(info["dimension"]), str(info["distanceMetric"])
        if info.get("dataType", "float32") != "float32":
            raise SourceError(f"{origin} stores {info['dataType']} vectors, not float32")
        _note_metric(metric, origin, progress)
        passages, pages, keys = _read_s3vectors(s3, bucket, index, text_key, dim, origin, progress)
    if not passages:
        raise SourceError(f"{origin} holds no vectors")
    if text_key is not None and all(p.text is None for p in passages):
        raise SourceError(
            f"no vector of {origin} has text in the metadata key {text_key!r}; "
            f"the first vector has: {', '.join(keys) or 'no metadata'}"
        )
    order = sorted(range(len(passages)), key=lambda i: str(passages[i].id))
    return write_held_out(
        np.concatenate(pages)[order],
        root=root,
        name=name,
        n_queries=n_queries,
        seed=seed,
        source=Source(kind="s3vectors", origin=origin, public=False),
        text_field=text_key,
        passages=[passages[i] for i in order],
    )


def _read_s3vectors(
    client: Any,
    bucket: str,
    index: str,
    text_key: str | None,
    dim: int,
    origin: str,
    progress: Progress,
) -> tuple[list[Passage], list[NDArray[np.float32]], list[str]]:
    """Every vector of the index, page by page, with its key and text, in the order ListVectors
    gives, and the metadata keys of the first vector."""
    passages: list[Passage] = []
    pages: list[NDArray[np.float32]] = []
    first_keys: list[str] = []
    paginator = client.get_paginator("list_vectors")
    for page in paginator.paginate(
        vectorBucketName=bucket,
        indexName=index,
        returnData=True,
        returnMetadata=text_key is not None,
        PaginationConfig={"PageSize": S3VECTORS_PAGE},
    ):
        rows = []
        for vector in page["vectors"]:
            values = vector.get("data", {}).get("float32")
            if values is None or len(values) != dim:
                count = 0 if values is None else len(values)
                raise SourceError(
                    f"vector {vector['key']!r} has {count} values; the index has {dim}"
                )
            text = None
            if text_key is not None:
                metadata = vector.get("metadata")
                if not passages:
                    first_keys = sorted(metadata or {})
                text = _text_of(f"vector {vector['key']!r}", metadata, text_key)
            passages.append(Passage(id=vector["key"], text=text))
            rows.append(values)
        if rows:
            pages.append(np.asarray(rows, dtype=np.float32))
        progress(f"read {len(passages):,} vectors from {origin}")
    return passages, pages, first_keys


QDRANT_PAGE = 1000
"""Points per scroll request."""
LIVE_TIMEOUT_S = 30
"""For a live search: the exact one reads every vector of the collection."""


@dataclass(frozen=True)
class QdrantAddress:
    """Where the vectors of a copy came from. ``origin`` is how the manifest names it."""

    url: str
    collection: str
    vector_name: str | None

    @property
    def origin(self) -> str:
        name = f"#{self.vector_name}" if self.vector_name else ""
        return f"{self.url}/collections/{self.collection}{name}"

    @classmethod
    def of(cls, origin: str) -> "QdrantAddress":
        # The URL holds no "#" (check_qdrant_url), and Qdrant allows no "/" in a collection name.
        place, _, vector_name = origin.partition("#")
        url, _, collection = place.rpartition("/collections/")
        return cls(url, collection, vector_name or None)


def _point_id(point_id: int | str | UUID) -> int | str:
    return str(point_id) if isinstance(point_id, UUID) else point_id


def check_qdrant_url(url: str) -> None:
    """Refuse a URL that can hold a user name, a password or a key: the import stores the URL."""
    if any(mark in url for mark in "@?#"):
        raise SourceError(
            "the Qdrant URL may hold only a host, a port and a path, because the import stores "
            "it: put the key in QDRANT_API_KEY, not in the URL"
        )


@contextmanager
def _qdrant(
    url: str,
    origin: str,
    *,
    api_key: str | None,
    client: "QdrantClient | None",
    timeout: int,
) -> "Iterator[QdrantClient]":
    """A Qdrant client, or ``client`` if given. Its errors become a one-line ``SourceError``.

    ``api_key`` None reads the ``QDRANT_API_KEY`` environment variable. No message shows the key,
    not even when the server repeats it.
    """
    check_qdrant_url(url)
    try:
        from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
        from qdrant_client.http.exceptions import ApiException, UnexpectedResponse
    except ImportError as error:
        raise SourceError(
            "the qdrant extra is not installed: run `uv sync --extra qdrant`"
        ) from error
    key = api_key or os.environ.get("QDRANT_API_KEY")

    def shown(reason: object) -> str:
        text = " ".join(str(reason).split())
        return text.replace(key, "***") if key else text

    try:
        if client is None:
            import qdrant_client

            client = qdrant_client.QdrantClient(url=url, api_key=key, timeout=timeout)
        yield client
    except UnexpectedResponse as error:
        if error.status_code in (401, 403):
            raise SourceError(
                f"the Qdrant server at {url} refused the request ({error.status_code}): it needs "
                "an API key that may read the collection (QDRANT_API_KEY)"
            ) from error
        try:
            reason = error.structured()["status"]["error"]
        except (ValueError, KeyError, TypeError):  # not the server's own JSON: a proxy's page
            reason = error.reason_phrase
        raise SourceError(f"cannot read {origin}: {error.status_code} {shown(reason)}") from error
    except ResourceExhaustedResponse as error:
        raise SourceError(
            f"the Qdrant server at {url} limits how often it may be read: try again in "
            f"{error.retry_after_s} s"
        ) from error
    except SourceError:
        raise
    # The in-memory client raises ValueError for a missing collection, the server ApiException.
    # OSError: the client cannot start, for example because it cannot read the certificates.
    except (ApiException, ValueError, OSError) as error:
        raise SourceError(f"cannot read {origin}: {shown(error)}") from error


def list_qdrant_collections(
    *, url: str, api_key: str | None = None, client: "QdrantClient | None" = None
) -> list[str]:
    """The names of the collections that the key may see."""
    with _qdrant(url, url, api_key=api_key, client=client, timeout=LOOK_UP_TIMEOUT_S) as qdrant:
        return sorted(c.name for c in qdrant.get_collections().collections)


@dataclass(frozen=True)
class QdrantVector:
    """One dense vector that every point of a collection has."""

    name: str | None
    """None for the unnamed vector."""
    dim: int
    distance: str
    hnsw: SourceHnsw | None
    """None when the collection builds no HNSW index."""


@dataclass(frozen=True)
class QdrantCollection:
    """What a Qdrant collection holds."""

    name: str
    n_points: int | None
    """The server's own count, which can be approximate."""
    vectors: list[QdrantVector]
    """The vectors that can be imported: dense, one per point."""
    text_fields: list[str]
    """Payload fields that hold text in the first points, the longest text first."""


def describe_qdrant_collection(
    *,
    url: str,
    collection: str,
    api_key: str | None = None,
    client: "QdrantClient | None" = None,
) -> QdrantCollection:
    """One collection, with the payload field names of its first points."""
    origin = f"{url}/collections/{collection}"
    with _qdrant(url, origin, api_key=api_key, client=client, timeout=LOOK_UP_TIMEOUT_S) as qdrant:
        info = qdrant.get_collection(collection)
        config = info.config.params.vectors or {}
        named: dict[str | None, VectorParams] = (
            {name: params for name, params in config.items()}
            if isinstance(config, dict)
            else {None: config}
        )
        first, _ = qdrant.scroll(
            collection, limit=DESCRIBED_ITEMS, with_payload=True, with_vectors=False
        )
        return QdrantCollection(
            name=collection,
            n_points=info.points_count,
            vectors=[
                QdrantVector(
                    name=name,
                    dim=int(params.size),
                    distance=str(params.distance.value),
                    hnsw=_source_hnsw(info.config.hnsw_config, params),
                )
                for name, params in named.items()
                if params.multivector_config is None
            ],
            text_fields=_text_fields(point.payload for point in first),
        )


def _source_hnsw(collection: "HnswConfig", vector: "VectorParams") -> SourceHnsw | None:
    """The settings of a vector's HNSW index: its own ones, else those of the collection."""
    own = vector.hnsw_config
    m = collection.m if own is None or own.m is None else own.m
    ef = collection.ef_construct if own is None or own.ef_construct is None else own.ef_construct
    return SourceHnsw(m=m, ef_construction=ef) if m else None  # m 0 turns the graph off


def _dense_params(
    config: "VectorsConfig | None", vector_name: str | None, collection: str
) -> "VectorParams":
    """The parameters of the one dense vector the import reads."""
    if not config:  # None, or no named vectors at all
        raise SourceError(f"collection {collection!r} has no dense vectors")
    if isinstance(config, dict):
        names = ", ".join(sorted(config))
        if vector_name is None:
            raise SourceError(
                f"collection {collection!r} has named vectors ({names}); choose one with "
                "--vector-name"
            )
        params = config.get(vector_name)
        if params is None:
            raise SourceError(
                f"collection {collection!r} has no vector named {vector_name!r}; it has {names}"
            )
    else:
        if vector_name is not None:
            raise SourceError(
                f"collection {collection!r} has one unnamed vector; leave out --vector-name"
            )
        params = config
    if params.multivector_config is not None:
        raise SourceError(f"collection {collection!r} stores multivectors, which are not supported")
    return params


def import_qdrant(
    *,
    url: str,
    collection: str,
    vector_name: str | None,
    text_field: str | None = None,
    root: Path,
    name: str,
    n_queries: int | None = None,
    seed: int = DEFAULT_SPLIT_SEED,
    progress: Progress = lambda _: None,
    client: "QdrantClient | None" = None,
    page_size: int = QDRANT_PAGE,
) -> Manifest:
    """Import every point of a Qdrant collection as the stored dataset ``name``.

    Scrolls through the collection and reads one dense vector per point: the unnamed vector,
    or ``vector_name``. Points are sorted by id (integers first, then UUIDs). The API key, if
    the server needs one, comes from the ``QDRANT_API_KEY`` environment variable only, so it
    never appears in a command line or shell history, and it is never stored. Qdrant stores
    cosine vectors normalized, so that is what the import reads for them. ``client`` replaces
    the Qdrant client, for tests.

    ``text_field`` names the payload field that holds each point's text. The import then keeps
    that text and the point id beside the vectors. No other field is stored, and without
    ``text_field`` no payload is read.
    """
    origin = QdrantAddress(url, collection, vector_name).origin
    with _qdrant(url, origin, api_key=None, client=client, timeout=60) as qdrant:
        info = qdrant.get_collection(collection)
        params = _dense_params(info.config.params.vectors, vector_name, collection)
        _note_metric(str(params.distance.value), origin, progress)
        passages, pages = _read_qdrant(
            qdrant,
            collection,
            vector_name,
            text_field,
            int(params.size),
            origin,
            progress,
            page_size,
        )
        if text_field is not None and passages and all(p.text is None for p in passages):
            raise SourceError(_no_such_field(qdrant, collection, text_field))
    if not passages:
        raise SourceError(f"{origin} holds no points")
    # Integer ids first, then UUIDs as text.
    order = sorted(
        range(len(passages)), key=lambda i: (isinstance(passages[i].id, str), passages[i].id)
    )
    return write_held_out(
        np.concatenate(pages)[order],
        root=root,
        name=name,
        n_queries=n_queries,
        seed=seed,
        source=Source(kind="qdrant", origin=origin, public=False),
        text_field=text_field,
        passages=[passages[i] for i in order],
        source_hnsw=_source_hnsw(info.config.hnsw_config, params),
    )


def _no_such_field(client: "QdrantClient", collection: str, text_field: str) -> str:
    """The error for a text field that no point has, with the names of the fields there are."""
    points, _ = client.scroll(collection, limit=1, with_payload=True, with_vectors=False)
    fields = ", ".join(sorted(points[0].payload or {})) if points else ""
    return (
        f"no point of collection {collection!r} has text in the payload field {text_field!r}; "
        f"the first point has: {fields or 'no payload'}"
    )


def _read_qdrant(
    client: "QdrantClient",
    collection: str,
    vector_name: str | None,
    text_field: str | None,
    dim: int,
    origin: str,
    progress: Progress,
    page_size: int,
) -> tuple[list[Passage], list[NDArray[np.float32]]]:
    """Every point's dense vector, page by page, with its id and text, in scroll order."""
    passages: list[Passage] = []
    pages: list[NDArray[np.float32]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            limit=page_size,
            offset=offset,
            with_vectors=[vector_name] if vector_name else True,
            with_payload=False if text_field is None else [text_field],
        )
        rows = []
        for point in points:
            stored = point.vector
            vector = (
                stored.get(vector_name)
                if vector_name is not None and isinstance(stored, dict)
                else stored
            )
            if not isinstance(vector, list) or len(vector) != dim:
                raise SourceError(f"point {point.id!r} has no dense vector of {dim} values")
            text = (
                None
                if text_field is None
                else _text_of(f"point {point.id!r}", point.payload, text_field)
            )
            passages.append(Passage(id=_point_id(point.id), text=text))
            rows.append(vector)
        if rows:
            pages.append(np.asarray(rows, dtype=np.float32))
        progress(f"read {len(passages):,} points from {origin}")
        if offset is None:
            return passages, pages


@dataclass(frozen=True)
class Hit:
    """One result of a search in the source."""

    id: int | str
    score: float
    """The source's own score: higher is nearer."""
    text: str | None


@dataclass(frozen=True)
class QdrantAnswer:
    """What a Qdrant collection answers to one query vector, best first."""

    found: list[Hit]
    """The search that an app gets."""
    exact: list[Hit]
    """The search that compares every vector: the right answer."""
    n_points: int | None
    """The server's own count, which can be approximate."""
    n_indexed: int | None
    """Vectors in the server's HNSW index, by its own count. 0: it has none and compares all."""


def search_qdrant(
    address: QdrantAddress,
    vector: NDArray[np.float32],
    *,
    k: int,
    text_field: str,
    hnsw_ef: int | None = None,
    api_key: str | None = None,
) -> QdrantAnswer:
    """Search a collection with one query vector, as an app does and exactly.

    ``hnsw_ef`` None leaves the choice to the server, as an app does that does not set it. The
    exact search ignores the HNSW index and quantized vectors. ``api_key`` None reads
    ``QDRANT_API_KEY``. Reads only; of the payload, only ``text_field``.
    """
    collection, origin = address.collection, address.origin
    with _qdrant(
        address.url, origin, api_key=api_key, client=None, timeout=LIVE_TIMEOUT_S
    ) as qdrant:
        from qdrant_client.http.models import (
            Distance,
            QuantizationSearchParams,
            QueryRequest,
            SearchParams,
        )

        info = qdrant.get_collection(collection)
        params = _dense_params(info.config.params.vectors, address.vector_name, collection)
        # The order by the other distances changes with the length of the query vector, and the
        # playground keeps its direction only.
        if params.distance not in (Distance.COSINE, Distance.DOT):
            raise SourceError(
                f"collection {collection!r} uses {params.distance.value} distance: the live test "
                "supports only cosine and dot"
            )
        if params.size != len(vector):
            raise SourceError(
                f"the vectors of collection {collection!r} have {params.size:,} numbers now, and "
                f"the copy has {len(vector):,}: connect it again"
            )
        strict = info.config.strict_mode_config
        if strict is not None and strict.enabled and strict.search_allow_exact is False:
            raise SourceError(
                f"collection {collection!r} forbids exact search (strict mode, "
                "search_allow_exact): without it the live test cannot know the right texts"
            )
        exactly = SearchParams(exact=True, quantization=QuantizationSearchParams(ignore=True))
        answers = qdrant.query_batch_points(
            collection,
            [
                QueryRequest(
                    query=vector.tolist(),
                    using=address.vector_name,
                    limit=k,
                    params=search,
                    with_payload=[text_field],
                )
                for search in (SearchParams(hnsw_ef=hnsw_ef) if hnsw_ef else None, exactly)
            ],
            timeout=LIVE_TIMEOUT_S,
        )
        found, exact = (_hits(answer, text_field) for answer in answers)
    return QdrantAnswer(
        found=found, exact=exact, n_points=info.points_count, n_indexed=info.indexed_vectors_count
    )


def _hits(answer: "QueryResponse", text_field: str) -> list[Hit]:
    return [
        Hit(
            id=_point_id(point.id),
            score=point.score,
            text=_text_of(f"point {point.id!r}", point.payload, text_field),
        )
        for point in answer.points
    ]
