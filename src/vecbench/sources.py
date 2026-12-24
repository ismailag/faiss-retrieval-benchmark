"""Importers: read vectors from a public dataset or a local file once and store them.

Public datasets come from a fixed list with a pinned size and SHA-256. The file is checked
before it is parsed, so the parser only ever sees the bytes that were pinned, even though the
download is plain HTTP. Every import writes through ``vecbench.store``. The importers for
vector databases (Amazon S3 Vectors, Qdrant) are in ``vecbench.databases``.
"""

import hashlib
import os
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from vecbench.files import CHUNK_BYTES, sha256_of
from vecbench.metrics import recall_at_k
from vecbench.search import Metric, build_index, make_searcher, prepare
from vecbench.store import Manifest, Passage, Source, SourceHnsw, SourceText, write_dataset

DOWNLOAD_TIMEOUT_S = 60
"""Per read: a stalled connection fails instead of hanging."""
GROUND_TRUTH_QUERIES = 100
GROUND_TRUTH_K = 10
MIN_GROUND_TRUTH_AGREEMENT = 0.99
"""Exact search and the published neighbors may differ only on near-equal scores."""
DEFAULT_HELD_OUT_QUERIES = 1_000
"""Vectors held out as queries when a source has no query set of its own: at most a fifth of
them, so that a small source keeps most of its vectors as the base."""
DEFAULT_SPLIT_SEED = 0

_REPORT_EVERY = 10 << 20

Progress = Callable[[str], None]


class SourceError(ValueError):
    """A source could not be read: a missing client library, credentials, access or data.

    A ``ValueError``, like ``StoredDatasetError``: callers catch every import failure as one.
    Invalid arguments from the caller raise a plain ``ValueError``.
    """


@dataclass(frozen=True, kw_only=True)
class PinnedFile:
    """A public file that is used only with exactly these bytes."""

    url: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, kw_only=True)
class AnnBenchmarksFile(PinnedFile):
    """One dataset file published by ann-benchmarks (https://github.com/erikbern/ann-benchmarks)."""

    name: str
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
            raise SourceError(
                f"{path.name} uses distance {distance!r}; the benchmark needs 'angular' (cosine)"
            )
        missing = [key for key in ("train", "test", "neighbors") if key not in f]
        if missing:
            raise SourceError(f"{path.name} has no {', '.join(missing)} dataset")
        data = AnnBenchmarksData(
            train=np.ascontiguousarray(f["train"][:], dtype=np.float32),
            test=np.ascontiguousarray(f["test"][:], dtype=np.float32),
            neighbors=np.asarray(f["neighbors"][:], dtype=np.int64),
        )
    if data.neighbors.shape[0] != data.test.shape[0]:
        raise SourceError(f"{path.name} has neighbors for {data.neighbors.shape[0]} queries")
    return data


def _check_pinned(label: str, size: int, sha256: str, spec: PinnedFile) -> None:
    if (size, sha256) != (spec.size_bytes, spec.sha256):
        raise SourceError(
            f"{label} has {size:,} bytes and SHA-256 {sha256}; expected {spec.size_bytes:,} "
            f"bytes and {spec.sha256}"
        )


def _download(spec: PinnedFile, dest: Path, progress: Progress) -> None:
    """Download ``spec.url`` to ``dest``; ``dest`` appears only with the pinned bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    received = 0
    next_report = _REPORT_EVERY
    progress(f"downloading {spec.url} ({spec.size_bytes / 1e6:,.0f} MB)")
    try:
        # The URL comes from a pinned entry in the code, never from user input.
        with (
            urllib.request.urlopen(spec.url, timeout=DOWNLOAD_TIMEOUT_S) as response,
            part.open("wb") as out,
        ):
            while chunk := response.read(CHUNK_BYTES):
                received += len(chunk)
                if received > spec.size_bytes:
                    raise SourceError(
                        f"{spec.url} sent more than the expected {spec.size_bytes:,} bytes"
                    )
                digest.update(chunk)
                out.write(chunk)
                if received >= next_report:
                    progress(f"downloaded {received / 1e6:,.0f} of {spec.size_bytes / 1e6:,.0f} MB")
                    next_report += _REPORT_EVERY
        _check_pinned(spec.url, received, digest.hexdigest(), spec)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def fetch_pinned(spec: PinnedFile, dest: Path, progress: Progress = lambda _: None) -> None:
    """Make sure that ``dest`` holds the pinned bytes, downloading it when it is not there yet.

    Raises ``SourceError`` when the file that is there, or the download, has other bytes.
    """
    if not dest.exists():
        _download(spec, dest, progress)
    progress(f"checking {dest}")
    _check_pinned(str(dest), *sha256_of([dest]), spec)


def _ground_truth_agreement(data: AnnBenchmarksData) -> float:
    """Mean overlap of FAISS exact top-k with the published top-k on the first queries.

    Raises ``SourceError`` below ``MIN_GROUND_TRUTH_AGREEMENT``: the file's vectors and its
    neighbors do not belong together, or the distance is not the one it names.
    """
    n = min(GROUND_TRUTH_QUERIES, len(data.test))
    k = min(GROUND_TRUTH_K, data.neighbors.shape[1], len(data.train))
    base = prepare(data.train, Metric.COSINE)
    queries = prepare(data.test[:n], Metric.COSINE)
    ours = make_searcher(build_index(base, Metric.COSINE).index, k=k)(queries).ids
    agreement = recall_at_k(ours, data.neighbors[:n, :k], k=k)
    if agreement < MIN_GROUND_TRUTH_AGREEMENT:
        raise SourceError(
            f"FAISS exact top-{k} and the published neighbors agree on {agreement:.3f} of the "
            f"results; expected at least {MIN_GROUND_TRUTH_AGREEMENT}"
        )
    return agreement


def _held_out_rows(n: int, n_queries: int, *, seed: int) -> NDArray[np.bool_]:
    """Which of ``n`` rows are held out: ``n_queries`` of them, drawn at random with ``seed``."""
    if not 1 <= n_queries < n:
        raise ValueError(
            f"n_queries must be between 1 and {n - 1} (the source holds {n} vectors), "
            f"got {n_queries}"
        )
    held_out = np.zeros(n, dtype=bool)
    held_out[np.random.default_rng(seed).choice(n, size=n_queries, replace=False)] = True
    return held_out


def held_out_split(
    vectors: NDArray[Any], n_queries: int, *, seed: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Move ``n_queries`` rows, drawn at random with ``seed``, out of ``vectors`` into queries.

    For sources without a query set. The base keeps the source's order, and no query is also a
    base vector, so exact search never finds the query itself.
    """
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be a 2-D array, got {vectors.ndim}-D")
    held_out = _held_out_rows(len(vectors), n_queries, seed=seed)
    return vectors[~held_out], vectors[held_out]


def write_held_out(
    vectors: NDArray[Any],
    *,
    root: Path,
    name: str,
    n_queries: int | None,
    seed: int,
    source: Source,
    text_field: str | None = None,
    passages: Sequence[Passage] = (),
    source_hnsw: SourceHnsw | None = None,
) -> Manifest:
    """Hold out ``n_queries`` of ``vectors`` as queries and write the stored dataset.

    ``n_queries`` None holds out ``DEFAULT_HELD_OUT_QUERIES``, or a fifth of a smaller source.
    With ``text_field``, ``passages[i]`` is the text behind ``vectors[i]`` and stays with it.
    """
    if n_queries is None:
        n_queries = max(1, min(DEFAULT_HELD_OUT_QUERIES, len(vectors) // 5))
    base, queries = held_out_split(vectors, n_queries, seed=seed)
    text = None
    if text_field is not None:
        held_out = _held_out_rows(len(vectors), n_queries, seed=seed)
        rows = list(zip(passages, held_out, strict=True))
        text = SourceText(
            field=text_field,
            base=[passage for passage, held in rows if not held],
            queries=[passage for passage, held in rows if held],
        )
    return write_dataset(
        root,
        name,
        base,
        queries,
        source=source,
        query_split="held_out",
        split_seed=seed,
        text=text,
        source_hnsw=source_hnsw,
    )


def _import_ann_benchmarks_file(
    path: Path, *, root: Path, name: str, source: Source, progress: Progress
) -> Manifest:
    """Parse a checked ann-benchmarks file, verify its neighbors and write the stored dataset."""
    data = read_ann_benchmarks(path)
    progress("comparing FAISS exact search with the published neighbors")
    agreement = _ground_truth_agreement(data)
    progress(f"writing the stored dataset {name!r}")
    return write_dataset(
        root, name, data.train, data.test, source=source, ground_truth_agreement=agreement
    )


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
        fetch_pinned(spec, file, progress)
    else:
        progress(f"checking {file}")
        _check_pinned(str(file), *sha256_of([file]), spec)
    source = Source(
        kind="ann-benchmarks", origin=spec.name, public=True, url=spec.url, license=spec.license
    )
    return _import_ann_benchmarks_file(
        file, root=root, name=spec.name, source=source, progress=progress
    )


def import_file(
    path: Path,
    *,
    root: Path,
    name: str,
    n_queries: int | None = None,
    seed: int | None = None,
    progress: Progress = lambda _: None,
) -> Manifest:
    """Import a local file as the stored dataset ``name`` under ``root``.

    ``.npy``: one 2-D array of vectors, loaded without pickle support; ``n_queries`` rows
    (default ``DEFAULT_HELD_OUT_QUERIES``, at most a fifth) are held out as queries with
    ``seed`` (default ``DEFAULT_SPLIT_SEED``). ``.hdf5`` or ``.h5``: the ann-benchmarks layout,
    with its own query split, so ``n_queries`` and ``seed`` must be left out; it gets the same
    check against its published neighbors as a public download. The path stays in the local
    manifest only; results never name it.
    """
    source = Source(kind="file", origin=str(path), public=False)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        progress(f"reading {path}")
        return write_held_out(
            np.load(path, allow_pickle=False),
            root=root,
            name=name,
            n_queries=n_queries,
            seed=DEFAULT_SPLIT_SEED if seed is None else seed,
            source=source,
        )
    if suffix in (".hdf5", ".h5"):
        if n_queries is not None or seed is not None:
            raise ValueError(
                f"{path.name} has its own queries: leave out n_queries and seed, which apply "
                "to .npy files only"
            )
        progress(f"reading {path}")
        return _import_ann_benchmarks_file(
            path, root=root, name=name, source=source, progress=progress
        )
    raise ValueError(
        f"unsupported file type {path.suffix!r}: use .npy (one 2-D array of vectors) or "
        ".hdf5 (the ann-benchmarks layout)"
    )
