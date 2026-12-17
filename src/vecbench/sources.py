"""Importers: read vectors from a source once and write them as a stored dataset.

Public datasets come from a fixed list with a pinned size and SHA-256. The file is checked
before it is parsed, so the parser only ever sees the bytes that were pinned, even though the
download is plain HTTP. Every import writes through ``vecbench.store``.

Amazon S3 Vectors and Qdrant are data sources only: their vectors are read once, sorted by key
so that the same content always gives the same stored dataset, and a seeded sample is held out
as queries. Their client libraries are optional extras, imported only by their importer.
"""

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from vecbench.metrics import recall_at_k
from vecbench.search import Metric, build_index, make_searcher, prepare
from vecbench.store import Manifest, Source, write_dataset

DOWNLOAD_TIMEOUT_S = 60
"""Per read: a stalled connection fails instead of hanging."""
GROUND_TRUTH_QUERIES = 100
GROUND_TRUTH_K = 10
MIN_GROUND_TRUTH_AGREEMENT = 0.99
"""Exact search and the published neighbors may differ only on near-equal scores."""

_CHUNK = 1 << 20
_REPORT_EVERY = 50 << 20

Progress = Callable[[str], None]


class SourceError(Exception):
    """A source could not be read: a missing client library, credentials, access or data."""


@dataclass(frozen=True)
class AnnBenchmarksFile:
    """One dataset file published by ann-benchmarks (https://github.com/erikbern/ann-benchmarks)."""

    name: str
    url: str
    sha256: str
    size_bytes: int
    license: str
    """SPDX identifier of the data's license."""


# Pinned from the file downloaded on 2026-12-15 (sha256sum). Its contents were checked at
# import: 1,183,514 train and 10,000 test vectors of 100 dimensions, no zero, non-finite or
# duplicate rows, and FAISS exact top-10 matches the published neighbors.
# GloVe vectors are published under the Open Data Commons PDDL 1.0
# (https://nlp.stanford.edu/projects/glove/).
ANN_BENCHMARKS: dict[str, AnnBenchmarksFile] = {
    "glove-100-angular": AnnBenchmarksFile(
        name="glove-100-angular",
        url="http://ann-benchmarks.com/glove-100-angular.hdf5",
        sha256="544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4",
        size_bytes=485_413_888,
        license="PDDL-1.0",
    ),
}


@dataclass(frozen=True)
class AnnBenchmarksData:
    train: NDArray[np.float32]
    """The database vectors."""
    test: NDArray[np.float32]
    """The query vectors, disjoint from ``train``."""
    neighbors: NDArray[np.int64]
    """Published exact neighbors of each query, nearest first, as rows of ``train``."""


def read_ann_benchmarks(path: Path) -> AnnBenchmarksData:
    """Read an ann-benchmarks HDF5 file whose distance is ``angular`` (cosine)."""
    with h5py.File(path, "r") as f:
        distance = f.attrs.get("distance")
        if isinstance(distance, bytes):
            distance = distance.decode()
        if distance != "angular":
            raise ValueError(
                f"{path.name} uses distance {distance!r}; the benchmark needs 'angular' (cosine)"
            )
        missing = [key for key in ("train", "test", "neighbors") if key not in f]
        if missing:
            raise ValueError(f"{path.name} has no {', '.join(missing)} dataset")
        data = AnnBenchmarksData(
            train=np.ascontiguousarray(f["train"][:], dtype=np.float32),
            test=np.ascontiguousarray(f["test"][:], dtype=np.float32),
            neighbors=np.asarray(f["neighbors"][:], dtype=np.int64),
        )
    if data.neighbors.shape[0] != data.test.shape[0]:
        raise ValueError(f"{path.name} has neighbors for {data.neighbors.shape[0]} queries")
    return data


def _digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _check(label: str, size: int, sha256: str, spec: AnnBenchmarksFile) -> None:
    if (size, sha256) != (spec.size_bytes, spec.sha256):
        raise ValueError(
            f"{label} has {size:,} bytes and SHA-256 {sha256}; expected {spec.size_bytes:,} "
            f"bytes and {spec.sha256}"
        )


def _download(spec: AnnBenchmarksFile, dest: Path, progress: Progress) -> None:
    """Download ``spec.url`` to ``dest``; ``dest`` appears only with the pinned bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    received = 0
    next_report = _REPORT_EVERY
    progress(f"downloading {spec.url} ({spec.size_bytes / 1e6:,.0f} MB)")
    try:
        # The URL comes from the pinned list above, never from user input.
        with (
            urllib.request.urlopen(spec.url, timeout=DOWNLOAD_TIMEOUT_S) as response,
            part.open("wb") as out,
        ):
            while chunk := response.read(_CHUNK):
                received += len(chunk)
                if received > spec.size_bytes:
                    raise ValueError(
                        f"{spec.url} sent more than the expected {spec.size_bytes:,} bytes"
                    )
                digest.update(chunk)
                out.write(chunk)
                if received >= next_report:
                    progress(f"downloaded {received / 1e6:,.0f} MB")
                    next_report += _REPORT_EVERY
        _check(spec.url, received, digest.hexdigest(), spec)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def _ground_truth_agreement(data: AnnBenchmarksData) -> float:
    """Mean overlap of FAISS exact top-k with the published top-k on the first queries.

    Raises ``ValueError`` below ``MIN_GROUND_TRUTH_AGREEMENT``: the file's vectors and its
    neighbors do not belong together, or the distance is not the one it names.
    """
    n = min(GROUND_TRUTH_QUERIES, len(data.test))
    k = min(GROUND_TRUTH_K, data.neighbors.shape[1], len(data.train))
    base = prepare(data.train, Metric.COSINE)
    queries = prepare(data.test[:n], Metric.COSINE)
    ours = make_searcher(build_index(base, Metric.COSINE).index, k=k)(queries).ids
    agreement = recall_at_k(ours, data.neighbors[:n, :k], k=k)
    if agreement < MIN_GROUND_TRUTH_AGREEMENT:
        raise ValueError(
            f"FAISS exact top-{k} and the published neighbors agree on {agreement:.3f} of the "
            f"results; expected at least {MIN_GROUND_TRUTH_AGREEMENT}"
        )
    return agreement


def held_out_split(
    vectors: NDArray[Any], n_queries: int, *, seed: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Move ``n_queries`` rows, drawn at random with ``seed``, out of ``vectors`` into queries.

    For sources without a query set. The base keeps the source's order, and no query is also a
    base vector, so exact search never finds the query itself.
    """
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be a 2-D array, got {vectors.ndim}-D")
    n = len(vectors)
    if not 1 <= n_queries < n:
        raise ValueError(
            f"n_queries must be between 1 and {n - 1} (the source holds {n} vectors), "
            f"got {n_queries}"
        )
    held_out = np.zeros(n, dtype=bool)
    held_out[np.random.default_rng(seed).choice(n, size=n_queries, replace=False)] = True
    return vectors[~held_out], vectors[held_out]


def import_ann_benchmarks(
    spec: AnnBenchmarksFile,
    *,
    root: Path,
    downloads: Path,
    file: Path | None = None,
    progress: Progress = lambda _: None,
) -> Manifest:
    """Import a pinned ann-benchmarks file as the stored dataset ``spec.name`` under ``root``.

    Uses ``file`` when given, else ``downloads/<name>.hdf5``, downloading it first when it is
    not there yet. The file must have the pinned size and SHA-256 before it is parsed. The
    import fails, and writes nothing, when FAISS exact search disagrees with the published
    neighbors.
    """
    if file is None:
        file = downloads / f"{spec.name}.hdf5"
        if not file.exists():
            _download(spec, file, progress)
    progress(f"checking {file}")
    _check(str(file), *_digest(file), spec)
    data = read_ann_benchmarks(file)
    progress("comparing FAISS exact search with the published neighbors")
    agreement = _ground_truth_agreement(data)
    progress(f"writing the stored dataset {spec.name!r}")
    source = Source(
        kind="ann-benchmarks", origin=spec.name, public=True, url=spec.url, license=spec.license
    )
    return write_dataset(
        root, spec.name, data.train, data.test, source=source, ground_truth_agreement=agreement
    )


def import_file(path: Path, *, root: Path, name: str, n_queries: int, seed: int) -> Manifest:
    """Import a local file as the stored dataset ``name`` under ``root``.

    ``.npy``: one 2-D array of vectors, loaded without pickle support; ``n_queries`` rows are
    held out as queries (``held_out_split``). ``.hdf5`` or ``.h5``: the ann-benchmarks layout,
    with its own query split and the same check against its published neighbors as a public
    download. The path stays in the local manifest only; results never name it.
    """
    source = Source(kind="file", origin=str(path), public=False)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        vectors = np.load(path, allow_pickle=False)
        base, queries = held_out_split(vectors, n_queries, seed=seed)
        return write_dataset(
            root, name, base, queries, source=source, query_split="held_out", split_seed=seed
        )
    if suffix in (".hdf5", ".h5"):
        data = read_ann_benchmarks(path)
        agreement = _ground_truth_agreement(data)
        return write_dataset(
            root, name, data.train, data.test, source=source, ground_truth_agreement=agreement
        )
    raise ValueError(
        f"unsupported file type {path.suffix!r}: use .npy (one 2-D array of vectors) or "
        ".hdf5 (the ann-benchmarks layout)"
    )


S3VECTORS_PAGE = 1000
"""ListVectors page size: the largest the API accepts."""
_NO_AWS_CREDENTIALS = (
    "no AWS credentials found. boto3 looks for them in the environment "
    "(AWS_ACCESS_KEY_ID, AWS_PROFILE), in ~/.aws/credentials and ~/.aws/config (profiles, SSO) "
    "and in instance or container roles"
)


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
    root: Path,
    name: str,
    n_queries: int,
    seed: int,
    progress: Progress = lambda _: None,
    client: Any = None,
) -> Manifest:
    """Import every vector of an Amazon S3 Vectors index as the stored dataset ``name``.

    Reads the index with GetIndex and ListVectors (``returnData``), so the credentials need
    ``s3vectors:GetIndex``, ``s3vectors:ListVectors`` and ``s3vectors:GetVectors``. boto3
    finds them the usual way; they are never stored or printed. ``client`` replaces the boto3
    client, for tests.
    """
    origin = f"s3vectors://{bucket}/{index}"
    try:
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError as error:
        raise SourceError(
            "the s3vectors extra is not installed: run `uv sync --extra s3vectors`"
        ) from error
    if client is None:
        import boto3

        client = boto3.client("s3vectors", region_name=region)
    try:
        info = client.get_index(vectorBucketName=bucket, indexName=index)["index"]
        dim, metric = int(info["dimension"]), str(info["distanceMetric"])
        if info.get("dataType", "float32") != "float32":
            raise SourceError(f"{origin} stores {info['dataType']} vectors, not float32")
        _note_metric(metric, origin, progress)
        keys: list[str] = []
        pages: list[NDArray[np.float32]] = []
        paginator = client.get_paginator("list_vectors")
        for page in paginator.paginate(
            vectorBucketName=bucket,
            indexName=index,
            returnData=True,
            returnMetadata=False,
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
                keys.append(vector["key"])
                rows.append(values)
            if rows:
                pages.append(np.asarray(rows, dtype=np.float32))
            progress(f"read {len(keys):,} vectors from {origin}")
    except NoCredentialsError as error:
        raise SourceError(_NO_AWS_CREDENTIALS) from error
    except (BotoCoreError, ClientError) as error:
        raise SourceError(f"cannot read {origin}: {error}") from error
    if not keys:
        raise SourceError(f"{origin} holds no vectors")
    vectors = np.concatenate(pages)[np.argsort(np.array(keys), kind="stable")]
    base, queries = held_out_split(vectors, n_queries, seed=seed)
    return write_dataset(
        root,
        name,
        base,
        queries,
        source=Source(kind="s3vectors", origin=origin, public=False),
        query_split="held_out",
        split_seed=seed,
    )


QDRANT_PAGE = 1000
"""Points per scroll request."""


def _dense_params(config: Any, vector_name: str | None, collection: str) -> Any:
    """The parameters of the one dense vector the import reads."""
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
    if params is None:
        raise SourceError(f"collection {collection!r} has no dense vectors")
    if params.multivector_config is not None:
        raise SourceError(f"collection {collection!r} stores multivectors, which are not supported")
    return params


def import_qdrant(
    *,
    url: str,
    collection: str,
    vector_name: str | None,
    root: Path,
    name: str,
    n_queries: int,
    seed: int,
    progress: Progress = lambda _: None,
    client: Any = None,
    page_size: int = QDRANT_PAGE,
) -> Manifest:
    """Import every point of a Qdrant collection as the stored dataset ``name``.

    Scrolls through the collection and reads one dense vector per point: the unnamed vector,
    or ``vector_name``. Points are sorted by id (integers first, then UUIDs). The API key, if
    the server needs one, comes from the ``QDRANT_API_KEY`` environment variable only, so it
    never appears in a command line or shell history, and it is never stored. Qdrant stores
    cosine vectors normalized, so that is what the import reads for them. ``client`` replaces
    the Qdrant client, for tests.
    """
    origin = f"{url}/collections/{collection}" + (f"#{vector_name}" if vector_name else "")
    try:
        from qdrant_client.http.exceptions import ApiException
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
        dim = int(params.size)
        _note_metric(str(params.distance.value), origin, progress)
        ids: list[int | str] = []
        pages: list[NDArray[np.float32]] = []
        offset: Any = None
        while True:
            points, offset = client.scroll(
                collection,
                limit=page_size,
                offset=offset,
                with_vectors=[vector_name] if vector_name else True,
                with_payload=False,
            )
            rows = []
            for point in points:
                vector = point.vector.get(vector_name) if vector_name else point.vector
                if not isinstance(vector, list) or len(vector) != dim:
                    raise SourceError(f"point {point.id!r} has no dense vector of {dim} values")
                ids.append(point.id)
                rows.append(vector)
            if rows:
                pages.append(np.asarray(rows, dtype=np.float32))
            progress(f"read {len(ids):,} points from {origin}")
            if offset is None:
                break
    # The in-memory client raises ValueError for a missing collection, the server ApiException.
    except (ApiException, ValueError) as error:
        raise SourceError(f"cannot read {origin}: {error}") from error
    if not ids:
        raise SourceError(f"{origin} holds no points")
    order = sorted(range(len(ids)), key=lambda i: (isinstance(ids[i], str), ids[i]))
    vectors = np.concatenate(pages)[order]
    base, queries = held_out_split(vectors, n_queries, seed=seed)
    return write_dataset(
        root,
        name,
        base,
        queries,
        source=Source(kind="qdrant", origin=origin, public=False),
        query_split="held_out",
        split_seed=seed,
    )
