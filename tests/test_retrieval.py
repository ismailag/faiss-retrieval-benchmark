"""Search over every vector of a stored dataset, and the indexes kept in memory."""

import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pytest

from vecbench import retrieval
from vecbench.datasets import make_dataset
from vecbench.retrieval import open_dataset, searched_rows
from vecbench.search import (
    BuiltIndex,
    HnswParams,
    IvfParams,
    Metric,
    Vectors,
    build_index,
    normalize_rows,
)
from vecbench.store import QuerySplit, Source, StoredDatasetError, read_manifest, write_dataset

SOURCE = Source(kind="qdrant", origin="unit test", public=False)
N_BASE, N_QUERIES, DIM = 300, 40, 8


@pytest.fixture(autouse=True)
def _nothing_open() -> Iterator[None]:
    """Each test starts and ends without a dataset in memory."""
    retrieval._open = None
    yield
    retrieval._open = None


def write(root: Path, name: str = "mine", split: QuerySplit = "held_out") -> np.ndarray:
    """Store a dataset; return all its vectors, normalized, base first and then the queries."""
    v = make_dataset(
        n_base=N_BASE, n_queries=N_QUERIES, dim=DIM, n_clusters=5, spread=0.5, seed=len(name)
    )
    seed = 0 if split == "held_out" else None
    write_dataset(root, name, v.base, v.queries, source=SOURCE, query_split=split, split_seed=seed)
    return normalize_rows(np.vstack([v.base, v.queries]))


def test_held_out_vectors_are_searched_too(tmp_path: Path) -> None:
    everything = write(tmp_path)

    data = open_dataset(tmp_path, "mine")

    assert data.rows.tolist() == list(range(N_BASE + N_QUERIES))
    assert data.n_stored == N_BASE + N_QUERIES
    np.testing.assert_allclose(data.vectors(), everything, atol=1e-6)
    # Each vector finds itself, the held-out ones included.
    _, ids = data.exact.search(everything, 1)
    assert data.rows[ids[:, 0]].tolist() == data.rows.tolist()


def test_a_sources_own_queries_are_not_data_to_find(tmp_path: Path) -> None:
    write(tmp_path, split="source")

    data = open_dataset(tmp_path, "mine")

    assert data.rows.tolist() == list(range(N_BASE))
    assert data.n_stored == N_BASE


def test_a_large_dataset_is_searched_in_a_seeded_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    everything = write(tmp_path)
    monkeypatch.setattr(retrieval, "MAX_SEARCHED", 120)

    data = open_dataset(tmp_path, "mine")

    rows = data.rows.tolist()
    assert len(set(rows)) == 120
    assert rows == sorted(rows)
    assert max(rows) >= N_BASE, "held-out rows can be in the sample"
    assert data.n_stored == N_BASE + N_QUERIES
    np.testing.assert_allclose(data.vectors(), everything[rows], atol=1e-6)
    assert searched_rows(read_manifest(tmp_path, "mine")).tolist() == rows


@pytest.mark.parametrize("params", [HnswParams(m=8, ef_construction=40), IvfParams(nlist=4)])
def test_a_fast_index_holds_every_searched_vector(
    tmp_path: Path, params: HnswParams | IvfParams
) -> None:
    everything = write(tmp_path)
    expected = build_index(Vectors(everything), Metric.COSINE, params).index

    index = open_dataset(tmp_path, "mine").fast(params)

    assert index.ntotal == N_BASE + N_QUERIES
    # One build thread at this size, so the index is the one the benchmark would build.
    np.testing.assert_array_equal(
        index.search(everything[:20], 5)[1], expected.search(everything[:20], 5)[1]
    )


def test_same_index_is_built_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path)
    started, builds = threading.Barrier(4), []

    def counted(base: Vectors, metric: Metric, params: HnswParams | IvfParams) -> BuiltIndex:
        builds.append(params)
        return build_index(base, metric, params)

    monkeypatch.setattr(retrieval, "build_index", counted)
    data = open_dataset(tmp_path, "mine")

    def ask() -> faiss.Index:
        started.wait()
        return data.fast(HnswParams(m=8, ef_construction=40))

    with ThreadPoolExecutor(4) as pool:
        found = [f.result() for f in [pool.submit(ask) for _ in range(4)]]

    assert len(builds) == 1
    assert all(index is found[0] for index in found)


def test_the_last_two_fast_indexes_are_kept(tmp_path: Path) -> None:
    write(tmp_path)
    data = open_dataset(tmp_path, "mine")
    a, b, c = (HnswParams(m=m, ef_construction=10) for m in (4, 6, 8))

    first, second, third = data.fast(a), data.fast(b), data.fast(c)

    assert data.fast(b) is second
    assert data.fast(c) is third
    assert data.fast(a) is not first


def test_an_open_dataset_is_read_once_until_another_is_opened(tmp_path: Path) -> None:
    write(tmp_path, "one")
    write(tmp_path, "other")

    first = open_dataset(tmp_path, "one")

    assert open_dataset(tmp_path, "one") is first
    other = open_dataset(tmp_path, "other")
    assert not np.allclose(other.vectors(), first.vectors())
    assert open_dataset(tmp_path, "one") is not first


def test_changed_files_are_refused_even_when_open(tmp_path: Path) -> None:
    everything = write(tmp_path)
    open_dataset(tmp_path, "mine")
    queries = tmp_path / "mine" / "queries.npy"
    later = queries.stat().st_mtime_ns + 1_000_000_000
    np.save(queries, everything[:N_QUERIES])
    # The file clock ticks every few milliseconds, so a write right after the import can carry the
    # same time. A real change comes later.
    os.utime(queries, ns=(later, later))

    with pytest.raises(StoredDatasetError, match="import it again"):
        open_dataset(tmp_path, "mine")


def test_a_large_build_uses_more_threads_and_restores_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path)
    seen = []

    def watched(base: Vectors, metric: Metric, params: HnswParams | IvfParams) -> BuiltIndex:
        seen.append(faiss.omp_get_max_threads())
        return build_index(base, metric, params)

    monkeypatch.setattr(retrieval, "build_index", watched)
    monkeypatch.setattr(retrieval, "BUILD_THREADS", 3)
    data = open_dataset(tmp_path, "mine")
    before = faiss.omp_get_max_threads()

    data.fast(IvfParams(nlist=2))
    monkeypatch.setattr(retrieval, "ONE_THREAD_BUILD", 10)
    data.fast(IvfParams(nlist=3))

    assert seen == [1, 3]
    assert faiss.omp_get_max_threads() == before
