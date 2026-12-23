"""Search over every vector of a stored dataset, with indexes that stay in memory.

A question to someone's own data must be able to find each of its texts, so a search reads all
vectors of the source: the base and the queries that the import held out of it. Above
``MAX_SEARCHED`` vectors it reads a seeded sample, and ``n_stored`` tells the caller so.

Building an index takes seconds and searching it milliseconds, so this module keeps the vectors
and exact index of one dataset, and the last ``KEPT_FAST_INDEXES`` HNSW or IVF indexes built on
it. Opening another dataset frees them. The benchmark does not use this module.
"""

import os
import threading
from pathlib import Path

import faiss
import numpy as np
from numpy.typing import NDArray

from vecbench.search import HnswParams, IvfParams, Metric, Vectors, build_index, prepare
from vecbench.store import Manifest, check_dataset, read_vectors, source_vector_count

MAX_SEARCHED = 100_000
"""The most vectors a search reads."""
SEARCHED_SEED = 0
"""Seed of the sample that is searched when a dataset holds more than ``MAX_SEARCHED``."""
KEPT_FAST_INDEXES = 2
"""HNSW and IVF indexes kept per dataset, so that comparing two settings rebuilds neither."""
ONE_THREAD_BUILD = 10_000
"""Up to this many vectors an index is built on one thread, which gives the same HNSW graph each
time. A larger one is built on ``BUILD_THREADS``: its graph can differ a little between builds."""
BUILD_THREADS = min(8, os.cpu_count() or 1)
_CHUNK = 4_096


def searched_count(manifest: Manifest) -> int:
    """How many vectors a search reads."""
    return min(source_vector_count(manifest), MAX_SEARCHED)


def searched_rows(manifest: Manifest) -> NDArray[np.int64]:
    """The dataset rows that a search reads, ascending."""
    stored, searched = source_vector_count(manifest), searched_count(manifest)
    if stored == searched:
        return np.arange(stored, dtype=np.int64)
    rng = np.random.default_rng(SEARCHED_SEED)
    return np.sort(rng.choice(stored, size=searched, replace=False)).astype(np.int64)


class SearchedVectors:
    """The searched vectors of one stored dataset and the indexes built on them."""

    def __init__(self, manifest: Manifest, rows: NDArray[np.int64], exact: faiss.IndexFlat) -> None:
        self.rows = rows
        """The dataset row behind each index id, ascending."""
        self.n_stored = source_vector_count(manifest)
        """The source's vectors in the dataset; more than ``rows`` when a sample is searched."""
        self.exact = exact
        self._fast: dict[HnswParams | IvfParams, faiss.Index] = {}
        self._building = threading.Lock()

    def vectors(self) -> Vectors:
        """The normalized vectors, by index id: a view of the exact index's own memory."""
        n, dim = self.exact.ntotal, self.exact.d
        flat = faiss.rev_swig_ptr(self.exact.get_xb(), n * dim)
        return Vectors(flat.reshape(n, dim))

    def fast(self, params: HnswParams | IvfParams) -> faiss.Index:
        """The HNSW or IVF index with these build settings, built on first use."""
        # Without the lock first: a search on a built index must not wait for another build.
        index = self._fast.get(params)
        if index is not None:
            return index
        with self._building:
            index = self._fast.get(params)
            if index is None:
                index = self._build(params)
                # A new dict, not a changed one: other threads read the old one meanwhile.
                kept = list(self._fast.items())[-(KEPT_FAST_INDEXES - 1) :]
                self._fast = {**dict(kept), params: index}
            return index

    def _build(self, params: HnswParams | IvfParams) -> faiss.Index:
        before = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1 if len(self.rows) <= ONE_THREAD_BUILD else BUILD_THREADS)
        try:
            return build_index(self.vectors(), Metric.COSINE, params).index
        finally:
            faiss.omp_set_num_threads(before)


_open: tuple[tuple[Path, str, str], SearchedVectors] | None = None
_opening = threading.Lock()


def open_dataset(root: Path, name: str) -> SearchedVectors:
    """The searched vectors of a stored dataset, read once while its files do not change.

    Raises ``FileNotFoundError`` when the dataset does not exist and ``StoredDatasetError`` when
    its files changed after the import.
    """
    global _open
    manifest = check_dataset(root, name)
    key = (root, name, manifest.sha256)
    with _opening:
        if _open is None or _open[0] != key:
            _open = None  # free the old dataset before the new one is read
            _open = (key, _read(root, manifest))
        return _open[1]


def close_dataset(root: Path, name: str) -> None:
    """Free the vectors and indexes of a stored dataset, if they are in memory."""
    global _open
    with _opening:
        if _open is not None and _open[0][:2] == (root, name):
            _open = None


def _read(root: Path, manifest: Manifest) -> SearchedVectors:
    """Read the vectors into an exact index, in chunks, so that only one copy is ever held."""
    rows = searched_rows(manifest)
    exact = faiss.IndexFlatIP(manifest.dim)
    for start in range(0, len(rows), _CHUNK):
        chunk = read_vectors(root, manifest, rows[start : start + _CHUNK])
        exact.add(prepare(chunk, Metric.COSINE))
    return SearchedVectors(manifest, rows, exact)
