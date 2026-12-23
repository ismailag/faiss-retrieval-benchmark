"""Stored datasets: vectors imported once from a source and kept on disk with their origin.

This module owns the on-disk format. A stored dataset is a folder ``<root>/<name>/`` with
``base.npy`` and ``queries.npy`` (2-D, float32, C order) and ``manifest.json``. The manifest
records where the vectors came from and one SHA-256 over both array files, so a benchmark can
name the exact bytes it ran on and refuse files that changed after the import.

An import may also keep the text behind each vector, with the vector's id in its source, in
``text.jsonl``: one JSON object per line, the base rows first, then the queries. It has its own
SHA-256, so the identity of the vectors, and of every result on them, does not depend on it. The
benchmark never reads it.

Stored datasets serve the cosine-similarity benchmark: a zero vector has no direction, so the
import drops zero rows and counts them.
"""

import functools
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from vecbench.files import sha256_of
from vecbench.search import check_float_matrix

DEFAULT_DATA_ROOT = Path("data")
"""Stored datasets, relative to the repository root (git-ignored)."""
BASE_FILE = "base.npy"
QUERIES_FILE = "queries.npy"
MANIFEST_FILE = "manifest.json"
TEXT_FILE = "text.jsonl"
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
"""Lowercase letters, digits and hyphens: safe as a folder name, never a path."""


class StoredDatasetError(ValueError):
    """A stored dataset exists but cannot be used: its files changed or do not match."""


QuerySplit = Literal["source", "held_out"]
"""``source``: the source's own query set; ``held_out``: a seeded sample of its vectors."""
SourceKind = Literal["ann-benchmarks", "file", "s3vectors", "qdrant"]
"""The importer that read a stored dataset."""


def _check_split(query_split: QuerySplit, split_seed: int | None) -> None:
    if (split_seed is not None) != (query_split == "held_out"):
        raise ValueError("split_seed must be set exactly for a held_out query split")


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SourceKind
    """The importer that read the vectors."""
    origin: str
    """Where the vectors came from: a public dataset name, or a bucket, index, URL or path.
    Benchmark results repeat it only when ``public`` is true."""
    public: bool
    """True for public datasets, whose origin, URL and license results may name."""
    url: str | None = None
    license: str | None = None


class StoredText(BaseModel):
    """What the manifest records about ``text.jsonl``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str
    """The field of the source that held the text."""
    missing: int = Field(ge=0)
    """Stored vectors, base and queries, whose source had no text in that field."""
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class StoredEmbedding(BaseModel):
    """What the manifest records when vecbench made the vectors from the text itself."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """SHA-256 of the model file. A question can be searched only with the same model."""
    truncated: int = Field(ge=0)
    """Texts longer than the model reads: their vectors stand for their start only."""


class SourceHnsw(BaseModel):
    """The build settings of the HNSW index that the source searches the vectors with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    m: int = Field(ge=1)
    ef_construction: int = Field(ge=1)


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    name: str
    source: Source
    query_split: QuerySplit
    """``source``: the source's own query set, disjoint from the base. ``held_out``: rows
    drawn at random (``split_seed``) from the source's vectors and removed from the base."""
    split_seed: int | None = None
    n_base: int = Field(ge=1)
    n_queries: int = Field(ge=1)
    dim: int = Field(ge=1)
    dropped_zero_base: int = Field(ge=0)
    dropped_zero_queries: int = Field(ge=0)
    duplicate_base_rows: int = Field(ge=0)
    """Base rows that are bit-for-bit copies of an earlier base row."""
    ground_truth_agreement: float | None = Field(default=None, ge=0, le=1)
    """For sources that publish exact neighbors: mean overlap of FAISS exact top-k with the
    published top-k on a sample of queries, checked at import."""
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """SHA-256 of the bytes of ``base.npy`` followed by the bytes of ``queries.npy``."""
    text: StoredText | None = None
    """Set when the import kept the text behind each vector."""
    embedding: StoredEmbedding | None = None
    """Set when ``vecbench data embed`` made the vectors; None when a source provided them."""
    source_hnsw: SourceHnsw | None = None
    """Set when the source has an HNSW index and tells its settings (Qdrant)."""
    created_at: datetime

    @model_validator(mode="after")
    def _seed_matches_split(self) -> Self:
        _check_split(self.query_split, self.split_seed)
        return self


@dataclass(frozen=True)
class Passage:
    """The text behind one vector."""

    id: int | str
    """The vector's id in its source."""
    text: str | None
    """None when the source had no text for this vector."""


@dataclass(frozen=True)
class SourceText:
    """The passages of an import: one per base vector and one per query, in their order."""

    field: str
    base: Sequence[Passage]
    queries: Sequence[Passage]


@dataclass(frozen=True)
class StoredVectors:
    base: NDArray[np.float32]
    """Shape (n_base, dim), C-contiguous, finite, no zero rows."""
    queries: NDArray[np.float32]
    """Shape (n_queries, dim), same properties."""
    manifest: Manifest


@dataclass(frozen=True)
class StoredSample:
    """A seeded sample of the rows of a stored dataset."""

    base: NDArray[np.float32]
    """Shape (len(base_ids), dim), C-contiguous, finite."""
    base_ids: NDArray[np.int64]
    """The row of ``base.npy`` that each sampled base vector comes from, ascending."""
    queries: NDArray[np.float32]
    query_ids: NDArray[np.int64]
    """The row of ``queries.npy`` that each sampled query comes from, ascending."""
    manifest: Manifest


def _check_name(name: str) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"invalid dataset name {name!r}: use 1 to 64 lowercase letters, digits and "
            "hyphens, starting with a letter or digit"
        )


def check_new_dataset(root: Path, name: str) -> None:
    """Raise unless ``name`` is a valid name that no stored dataset in ``root`` has yet."""
    _check_name(name)
    if (root / name).exists():
        raise FileExistsError(f"a stored dataset {name!r} already exists in {root}")


def _clean(x: NDArray[Any], what: str) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Validate one array, convert it to float32 and drop its zero rows.

    Also returns which rows were kept.
    """
    x = np.asarray(x)
    check_float_matrix(x, what)
    # Check after the conversion: a large float64 value becomes inf in float32.
    with np.errstate(over="ignore"):
        x32 = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x32).all():
        raise ValueError(f"{what} must be finite in float32 (no NaN or inf)")
    nonzero = np.any(x32 != 0, axis=1)
    kept = x32 if nonzero.all() else np.ascontiguousarray(x32[nonzero])
    if len(kept) == 0:
        raise ValueError(f"{what} has no non-zero vectors")
    return kept, nonzero


def _duplicate_rows(x: NDArray[np.float32]) -> int:
    rows = x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1])))
    return len(x) - len(np.unique(rows))


def _digest(folder: Path) -> str:
    return sha256_of([folder / BASE_FILE, folder / QUERIES_FILE])[1]


def _kept_passages(
    passages: Sequence[Passage], kept: NDArray[np.bool_], what: str
) -> list[Passage]:
    if len(passages) != len(kept):
        raise ValueError(f"{len(passages)} passages for {len(kept)} {what} vectors")
    return [passage for passage, keep in zip(passages, kept, strict=True) if keep]


def _write_text(path: Path, field: str, passages: list[Passage]) -> StoredText:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in passages:
            # JSON escapes line breaks, so every passage is one line.
            f.write(json.dumps({"id": p.id, "text": p.text}, ensure_ascii=False) + "\n")
    return StoredText(
        field=field,
        missing=sum(p.text is None for p in passages),
        sha256=sha256_of([path])[1],
    )


def write_dataset(
    root: Path,
    name: str,
    base: NDArray[Any],
    queries: NDArray[Any],
    *,
    source: Source,
    query_split: QuerySplit = "source",
    split_seed: int | None = None,
    ground_truth_agreement: float | None = None,
    text: SourceText | None = None,
    embedding: StoredEmbedding | None = None,
    source_hnsw: SourceHnsw | None = None,
) -> Manifest:
    """Validate the vectors and write them as the stored dataset ``name`` under ``root``.

    The folder appears complete or not at all: the files are written to a temporary folder in
    ``root``, which is then renamed. An existing dataset of the same name is never replaced.
    """
    check_new_dataset(root, name)
    _check_split(query_split, split_seed)  # before any file is written
    base32, base_kept = _clean(base, "base")
    queries32, queries_kept = _clean(queries, "queries")
    if base32.shape[1] != queries32.shape[1]:
        raise ValueError(
            f"base dimension {base32.shape[1]} differs from query dimension {queries32.shape[1]}"
        )
    passages = (
        None
        if text is None
        else _kept_passages(text.base, base_kept, "base")
        + _kept_passages(text.queries, queries_kept, "query")
    )

    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}.", suffix=".tmp", dir=root))
    try:
        np.save(tmp / BASE_FILE, base32, allow_pickle=False)
        np.save(tmp / QUERIES_FILE, queries32, allow_pickle=False)
        manifest = Manifest(
            name=name,
            source=source,
            query_split=query_split,
            split_seed=split_seed,
            n_base=len(base32),
            n_queries=len(queries32),
            dim=base32.shape[1],
            dropped_zero_base=int(np.sum(~base_kept)),
            dropped_zero_queries=int(np.sum(~queries_kept)),
            duplicate_base_rows=_duplicate_rows(base32),
            ground_truth_agreement=ground_truth_agreement,
            sha256=_digest(tmp),
            text=(
                None
                if text is None or passages is None
                else _write_text(tmp / TEXT_FILE, text.field, passages)
            ),
            embedding=embedding,
            source_hnsw=source_hnsw,
            created_at=datetime.now(UTC),
        )
        (tmp / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n")
        os.rename(tmp, root / name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


def remove_dataset(root: Path, name: str) -> None:
    """Delete a stored dataset. The folder disappears at once: it is moved away, then deleted.

    A dataset with an unreadable manifest can be removed too. Raises ``FileNotFoundError`` for a
    folder without a manifest: it is not a stored dataset. A link is removed, not its target.
    """
    _check_name(name)
    if not (root / name / MANIFEST_FILE).is_file():
        raise FileNotFoundError(f"no stored dataset {name!r} in {root}")
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}.", suffix=".tmp", dir=root))
    try:
        os.rename(root / name, tmp / name)
    finally:
        shutil.rmtree(tmp)


def read_manifest(root: Path, name: str) -> Manifest:
    """Read the manifest of a stored dataset without loading or checking its arrays."""
    _check_name(name)
    path = root / name / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no stored dataset {name!r} in {root}")
    try:
        manifest = Manifest.model_validate_json(path.read_text())
    except ValidationError as error:
        raise StoredDatasetError(f"the manifest of dataset {name!r} is invalid: {error}") from error
    if manifest.name != name:
        raise StoredDatasetError(f"the manifest of dataset {name!r} names {manifest.name!r}")
    return manifest


def _check_digest(name: str, actual: str, manifest: Manifest) -> None:
    if actual != manifest.sha256:
        raise StoredDatasetError(
            f"the files of dataset {name!r} changed after the import (SHA-256 {actual}, "
            f"manifest {manifest.sha256}); import it again"
        )


def _check_layout(
    file: str, manifest: Manifest, rows: int, dtype: np.dtype[Any], shape: Any, c_order: bool
) -> None:
    expected = (rows, manifest.dim)
    if dtype != np.float32 or shape != expected or not c_order:
        raise StoredDatasetError(
            f"{file} of dataset {manifest.name!r} holds {dtype} with shape {shape}, "
            f"expected C-ordered float32 with shape {expected}"
        )


def _read_rows(
    folder: Path, file: str, rows: int, manifest: Manifest, ids: NDArray[np.int64]
) -> NDArray[np.float32]:
    """Rows ``ids`` of an array file, read one by one after checking its header.

    One read per row keeps memory at the size of the rows: a memory map would also map the
    pages around each row into the process (fault-around), which for a sparse sample of a
    large file is most of the file.
    """
    with (folder / file).open("rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise StoredDatasetError(
                f"{file} of dataset {manifest.name!r} has .npy version {version}"
            )
        _check_layout(file, manifest, rows, dtype, shape, not fortran or manifest.dim == 1)
        offset, row_bytes = f.tell(), manifest.dim * 4
        out = np.empty((len(ids), manifest.dim), dtype=np.float32)
        for i, row in enumerate(ids):
            data = os.pread(f.fileno(), row_bytes, offset + int(row) * row_bytes)
            if len(data) != row_bytes:
                raise StoredDatasetError(f"{file} of dataset {manifest.name!r} is truncated")
            out[i] = np.frombuffer(data, dtype=np.float32)
    return out


def _check_finite(x: NDArray[np.float32], file: str, name: str) -> NDArray[np.float32]:
    if not np.isfinite(x).all():
        raise StoredDatasetError(f"{file} of dataset {name!r} holds NaN or inf")
    return x


def load_dataset(root: Path, name: str, *, expect_sha256: str | None = None) -> StoredVectors:
    """Load a stored dataset after checking that its files are the ones the import wrote.

    Raises ``FileNotFoundError`` when the dataset does not exist and ``StoredDatasetError`` when
    its files changed, differ from ``expect_sha256``, or do not match the manifest.
    """
    manifest = read_manifest(root, name)
    folder = root / name
    actual = _digest(folder)
    _check_digest(name, actual, manifest)
    if expect_sha256 is not None and actual != expect_sha256:
        raise StoredDatasetError(f"dataset {name!r} has SHA-256 {actual}, expected {expect_sha256}")

    def array(file: str, rows: int) -> NDArray[np.float32]:
        x: NDArray[np.float32] = np.load(folder / file, allow_pickle=False)
        _check_layout(file, manifest, rows, x.dtype, x.shape, x.flags.c_contiguous)
        return _check_finite(x, file, name)

    return StoredVectors(
        base=array(BASE_FILE, manifest.n_base),
        queries=array(QUERIES_FILE, manifest.n_queries),
        manifest=manifest,
    )


FileState = tuple[int, int, int, int]
"""Device, inode, modification time (ns) and size of a file."""


def _state(path: Path) -> FileState:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=16)
def _cached_digest(folder: Path, _states: tuple[FileState, ...]) -> str:
    """The digest of the array files of ``folder``; ``_states`` keys the cache only."""
    return _digest(folder)


def check_dataset(root: Path, name: str) -> Manifest:
    """The manifest of a stored dataset, after checking its array files against the SHA-256.

    Like ``load_dataset``, but it loads nothing, and the digest is computed once per process for
    files whose device, inode, modification time and size did not change: the playground would
    otherwise hash a dataset of hundreds of megabytes on every request.
    """
    manifest = read_manifest(root, name)
    folder = root / name
    files = (folder / BASE_FILE, folder / QUERIES_FILE)
    _check_digest(name, _cached_digest(folder, tuple(_state(f) for f in files)), manifest)
    return manifest


def source_vector_count(manifest: Manifest) -> int:
    """How many stored vectors are the source's own data, which a search should find.

    They are the rows from 0: the base, then the held-out queries, which the import took out of
    the same vectors. A query set that the source provides is not data, so it does not count.
    """
    held_out = manifest.n_queries if manifest.query_split == "held_out" else 0
    return manifest.n_base + held_out


def read_vectors(root: Path, manifest: Manifest, rows: NDArray[np.int64]) -> NDArray[np.float32]:
    """The vectors of the given rows, in their order, as stored (not normalized).

    Rows count like those of ``read_passages``: the base first, then the queries, from row
    ``n_base``. Only these rows are read. Check the files first, with ``check_dataset``.
    """
    folder = root / manifest.name
    out = np.empty((len(rows), manifest.dim), dtype=np.float32)
    for file, stored, first in (
        (BASE_FILE, manifest.n_base, 0),
        (QUERIES_FILE, manifest.n_queries, manifest.n_base),
    ):
        here = (rows >= first) & (rows < first + stored)
        if here.any():
            found = _read_rows(folder, file, stored, manifest, rows[here] - first)
            out[here] = _check_finite(found, file, manifest.name)
    return out


def sample_dataset(
    root: Path, name: str, *, n_base: int, n_queries: int, seed: int
) -> StoredSample:
    """A seeded sample of ``n_base`` base rows and ``n_queries`` query rows of a stored dataset.

    Each count is capped at the stored rows. Only the sampled rows are read, so memory use
    does not grow with the dataset. The files are checked first (``check_dataset``).
    """
    manifest = check_dataset(root, name)
    folder = root / name

    base_rng, query_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))

    def rows(file: str, stored: int, wanted: int, rng: np.random.Generator) -> tuple[Any, Any]:
        ids = np.sort(rng.choice(stored, size=min(wanted, stored), replace=False)).astype(np.int64)
        return _check_finite(_read_rows(folder, file, stored, manifest, ids), file, name), ids

    base, base_ids = rows(BASE_FILE, manifest.n_base, n_base, base_rng)
    queries, query_ids = rows(QUERIES_FILE, manifest.n_queries, n_queries, query_rng)
    return StoredSample(
        base=base, base_ids=base_ids, queries=queries, query_ids=query_ids, manifest=manifest
    )


@functools.lru_cache(maxsize=16)
def _text_lines(path: Path, _state: FileState) -> tuple[str, NDArray[np.int64]]:
    """The SHA-256 of a text file and where each line starts, plus the end of the file.

    One pass; ``_state`` keys the cache only. The text itself is not kept in memory.
    """
    digest = hashlib.sha256()
    lengths = []
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            lengths.append(len(line))
    return digest.hexdigest(), np.cumsum([0, *lengths], dtype=np.int64)


def read_passages(root: Path, name: str, rows: Iterable[int]) -> list[Passage] | None:
    """The text behind the given rows of a stored dataset, or None if the import kept none.

    Row ``i`` is row ``i`` of ``base.npy``; the queries follow, from row ``n_base``. Only these
    rows are read. The file is checked against the manifest, once per process while it does not
    change (see ``check_dataset``).
    """
    manifest = read_manifest(root, name)
    if manifest.text is None:
        return None
    path = root / name / TEXT_FILE
    if not path.is_file():
        raise StoredDatasetError(f"{TEXT_FILE} of dataset {name!r} is missing; import it again")
    actual, starts = _text_lines(path, _state(path))
    if actual != manifest.text.sha256:
        raise StoredDatasetError(
            f"{TEXT_FILE} of dataset {name!r} changed after the import (SHA-256 {actual}, "
            f"manifest {manifest.text.sha256}); import it again"
        )
    passages = []
    with path.open("rb") as f:
        for row in rows:
            f.seek(int(starts[row]))
            stored = json.loads(f.read(int(starts[row + 1] - starts[row])))
            passages.append(Passage(id=stored["id"], text=stored["text"]))
    return passages
