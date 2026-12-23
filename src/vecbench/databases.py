"""Importers for vector databases: Amazon S3 Vectors and Qdrant.

Both are data sources only: their vectors are read once, sorted by key or point id so that the
same content always gives the same stored dataset, and a seeded sample is held out as queries
(``vecbench.sources.held_out_split``). Their own search is never timed. Their client libraries
are optional extras, imported only by their importer.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from vecbench.sources import (
    DEFAULT_HELD_OUT_QUERIES,
    DEFAULT_SPLIT_SEED,
    Progress,
    SourceError,
    write_held_out,
)
from vecbench.store import Manifest, Passage, Source

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import VectorParams, VectorsConfig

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


def _note_metric(metric: str, origin: str, progress: Progress) -> None:
    if metric.lower() != "cosine":
        progress(
            f"note: {origin} uses {metric} distance; the benchmark measures cosine similarity "
            "on the normalized vectors"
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
    n_queries: int = DEFAULT_HELD_OUT_QUERIES,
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
    try:
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError as error:
        raise SourceError(
            "the s3vectors extra is not installed: run `uv sync --extra s3vectors`"
        ) from error
    try:
        if client is None:
            import boto3

            session = boto3.session.Session(profile_name=profile, region_name=region)
            client = session.client("s3vectors")
        info = client.get_index(vectorBucketName=bucket, indexName=index)["index"]
        dim, metric = int(info["dimension"]), str(info["distanceMetric"])
        if info.get("dataType", "float32") != "float32":
            raise SourceError(f"{origin} stores {info['dataType']} vectors, not float32")
        _note_metric(metric, origin, progress)
        passages, pages, keys = _read_s3vectors(
            client, bucket, index, text_key, dim, origin, progress
        )
    except NoCredentialsError as error:
        raise SourceError(_NO_AWS_CREDENTIALS) from error
    except (BotoCoreError, ClientError) as error:
        raise SourceError(f"cannot read {origin}: {error}") from error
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
    n_queries: int = DEFAULT_HELD_OUT_QUERIES,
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
    origin = f"{url}/collections/{collection}" + (f"#{vector_name}" if vector_name else "")
    try:
        from qdrant_client.http.exceptions import ApiException, UnexpectedResponse
    except ImportError as error:
        raise SourceError(
            "the qdrant extra is not installed: run `uv sync --extra qdrant`"
        ) from error
    if client is None:
        import qdrant_client

        client = qdrant_client.QdrantClient(
            url=url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=60
        )
    try:
        info = client.get_collection(collection)
        params = _dense_params(info.config.params.vectors, vector_name, collection)
        _note_metric(str(params.distance.value), origin, progress)
        passages, pages = _read_qdrant(
            client,
            collection,
            vector_name,
            text_field,
            int(params.size),
            origin,
            progress,
            page_size,
        )
        if text_field is not None and passages and all(p.text is None for p in passages):
            raise SourceError(_no_such_field(client, collection, text_field))
    except UnexpectedResponse as error:
        if error.status_code in (401, 403):
            raise SourceError(
                f"the Qdrant server at {url} refused the request ({error.status_code}): set "
                "QDRANT_API_KEY to a key that may read the collection"
            ) from error
        raise SourceError(f"cannot read {origin}: {error}") from error
    except SourceError:
        raise
    # The in-memory client raises ValueError for a missing collection, the server ApiException.
    except (ApiException, ValueError) as error:
        raise SourceError(f"cannot read {origin}: {error}") from error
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
            point_id = str(point.id) if isinstance(point.id, UUID) else point.id
            passages.append(Passage(id=point_id, text=text))
            rows.append(vector)
        if rows:
            pages.append(np.asarray(rows, dtype=np.float32))
        progress(f"read {len(passages):,} points from {origin}")
        if offset is None:
            return passages, pages
