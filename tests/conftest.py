import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path

import faiss
import h5py
import numpy as np
import pytest

from vecbench.datasets import make_dataset
from vecbench.sources import AnnBenchmarksFile


@pytest.fixture(autouse=True, scope="session")
def _single_faiss_thread() -> Iterator[None]:
    """Run FAISS single-threaded in tests so HNSW graphs and results are reproducible."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(previous)


def _write_ann_benchmarks_file(
    path: Path, *, distance: str = "angular", wrong_neighbors: bool = False
) -> AnnBenchmarksFile:
    """A tiny file in the ann-benchmarks layout, with exact cosine neighbors."""
    data = make_dataset(n_base=80, n_queries=6, dim=8, n_clusters=3, spread=0.5, seed=4)
    unit_base = data.base / np.linalg.norm(data.base, axis=1, keepdims=True)
    unit_queries = data.queries / np.linalg.norm(data.queries, axis=1, keepdims=True)
    similarity = unit_queries @ unit_base.T
    neighbors = np.argsort(-similarity, axis=1)[:, :20]
    if wrong_neighbors:
        neighbors = neighbors[:, ::-1]
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = distance
        f["train"] = data.base
        f["test"] = data.queries
        f["neighbors"] = neighbors.astype(np.int32)
        f["distances"] = (1 - np.take_along_axis(similarity, neighbors, axis=1)).astype(np.float32)
    content = path.read_bytes()
    return AnnBenchmarksFile(
        name="tiny-angular",
        url=path.as_uri(),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        license="PDDL-1.0",
    )


@pytest.fixture
def ann_file() -> Callable[..., AnnBenchmarksFile]:
    """Writes a tiny ann-benchmarks file and returns a pinned entry for it."""
    return _write_ann_benchmarks_file
