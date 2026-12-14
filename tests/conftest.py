from collections.abc import Iterator

import faiss
import pytest


@pytest.fixture(autouse=True, scope="session")
def _single_faiss_thread() -> Iterator[None]:
    """Run FAISS single-threaded in tests so HNSW graphs and results are reproducible."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(previous)
