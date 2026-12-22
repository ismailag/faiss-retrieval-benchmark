import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import faiss
import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench.api import create_app
from vecbench.bench import run_benchmark
from vecbench.datasets import make_dataset
from vecbench.results import BenchConfig, BenchmarkResult, SyntheticDataset
from vecbench.search import HnswParams, IvfParams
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


@pytest.fixture(scope="session")
def tiny_config() -> dict[str, Any]:
    """A small benchmark: Flat, two HNSW builds and one IVF build, in that order."""
    return {
        "preset": "test",
        "dataset": SyntheticDataset(
            n_base=400, n_queries=30, dim=8, n_clusters=4, spread=0.5, seed=1
        ),
        "k": 5,
        "runs": 5,
        "hnsw": [HnswParams(m=8, ef_construction=20), HnswParams(m=4, ef_construction=10)],
        "ef_search": [5, 20],
        "ivf": [IvfParams(nlist=4)],
        "nprobe": [1, 4],
        "build_threads": 2,
        "search_threads": 1,
    }


@pytest.fixture(scope="module")
def result(tiny_config: dict[str, Any]) -> BenchmarkResult:
    """One run of ``tiny_config``; test modules with their own ``result`` fixture override it."""
    return run_benchmark(BenchConfig(**tiny_config))


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    """An empty published-results folder for one API test."""
    return tmp_path / "results"


@pytest.fixture
def client(results_dir: Path) -> TestClient:
    """The API, serving the published results in ``results_dir``."""
    return TestClient(create_app(results_dir=results_dir, data_dir=results_dir.parent / "data"))
