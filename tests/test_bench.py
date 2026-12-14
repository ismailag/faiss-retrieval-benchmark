import json
import os
import platform
import socket
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest
from pydantic import ValidationError

from vecbench.bench import (
    BenchConfig,
    BenchmarkResult,
    DatasetConfig,
    check_search_output,
    load_result,
    run_benchmark,
    write_result,
)
from vecbench.search import HnswParams

TINY: dict[str, Any] = {
    "preset": "test",
    "dataset": DatasetConfig(n_base=400, n_queries=30, dim=8, n_clusters=4, spread=0.5, seed=1),
    "k": 5,
    "runs": 5,
    "hnsw": [HnswParams(m=8, ef_construction=20), HnswParams(m=4, ef_construction=10)],
    "ef_search": [5, 20],
    "build_threads": 2,
    "search_threads": 1,
}
LABELS = ["Flat (exact)", "HNSW M=8 efC=20", "HNSW M=4 efC=10"]


@pytest.fixture(scope="module")
def result() -> BenchmarkResult:
    return run_benchmark(BenchConfig(**TINY))


# --- configuration -----------------------------------------------------------------------


def test_config_rejects_fewer_than_five_runs() -> None:
    with pytest.raises(ValidationError, match="runs"):
        BenchConfig(**{**TINY, "runs": 4})


def test_config_rejects_ef_search_below_k() -> None:
    with pytest.raises(ValidationError, match="ef_search value must be >= k"):
        BenchConfig(**{**TINY, "ef_search": [4, 20]})


def test_config_rejects_k_above_base_size() -> None:
    with pytest.raises(ValidationError, match="k must not exceed"):
        BenchConfig(**{**TINY, "k": 401, "ef_search": [401]})


# --- result structure ----------------------------------------------------------------------


def test_result_lists_every_index_and_case(result: BenchmarkResult) -> None:
    assert result.schema_version == 1
    assert [i.label for i in result.indexes] == LABELS
    flat, *hnsw = result.indexes
    assert [c.ef_search for c in flat.searches] == [None]
    for index in hnsw:
        assert [c.ef_search for c in index.searches] == [5, 20]


def test_every_measurement_has_one_value_per_run(result: BenchmarkResult) -> None:
    for index in result.indexes:
        assert len(index.add_seconds.values) == 5
        assert len(index.size_bytes.values) == 5
        for case in index.searches:
            measured = [
                case.recall_at_k,
                case.qps,
                case.latency_us.mean,
                case.latency_us.p50,
                case.latency_us.p95,
                case.latency_us.p99,
            ]
            for m in measured:
                assert len(m.values) == 5
                assert m.min <= m.median <= m.max


def test_flat_recall_is_exactly_one(result: BenchmarkResult) -> None:
    flat = result.indexes[0].searches[0]

    assert flat.recall_at_k.values == [1.0] * 5
    assert flat.distance_computations_per_query is None


def test_hnsw_cases_report_recall_and_distance_computations(result: BenchmarkResult) -> None:
    for index in result.indexes[1:]:
        for case in index.searches:
            assert all(0.0 <= r <= 1.0 for r in case.recall_at_k.values)
            assert case.distance_computations_per_query is not None
            assert 0 < case.distance_computations_per_query.median < 400


def test_weak_hnsw_recall_is_below_exact_and_rises_with_ef(result: BenchmarkResult) -> None:
    weak = result.indexes[2]
    low, high = (case.recall_at_k.median for case in weak.searches)

    assert weak.label == "HNSW M=4 efC=10"
    assert low < 0.95
    assert high > low


def test_latency_percentiles_are_ordered_in_every_run(result: BenchmarkResult) -> None:
    for index in result.indexes:
        for case in index.searches:
            lat = case.latency_us
            for p50, p95, p99 in zip(lat.p50.values, lat.p95.values, lat.p99.values, strict=True):
                assert 0 < p50 <= p95 <= p99
            assert all(q > 0 for q in case.qps.values)


def test_sizes_reflect_vectors_and_graph(result: BenchmarkResult) -> None:
    flat, hnsw_m8, _ = result.indexes

    assert result.raw_vector_bytes == 400 * 8 * 4
    assert flat.size_bytes.median >= result.raw_vector_bytes
    assert hnsw_m8.size_bytes.median > flat.size_bytes.median


def test_environment_and_config_are_recorded(result: BenchmarkResult) -> None:
    env = result.environment

    assert result.config == BenchConfig(**TINY)
    assert env.python == platform.python_version()
    assert env.faiss == faiss.__version__
    assert env.numpy == np.__version__
    assert (env.build_threads, env.search_threads, env.latency_threads) == (2, 1, 1)
    assert env.cache == "warm"
    assert env.cpu_model
    assert env.started_at <= env.finished_at
    assert set(result.definitions) >= {"recall_at_k", "latency_us", "qps", "size_bytes"}


def test_runs_alternate_order(result: BenchmarkResult) -> None:
    steps = result.run_order
    assert len(steps) == 5 * (1 + 2 * 2)

    first_index_per_round = [next(s.index for s in steps if s.round == r) for r in range(1, 6)]
    assert first_index_per_round == [LABELS[(r - 1) % 3] for r in range(1, 6)]

    ef_order = [
        [s.ef_search for s in steps if s.round == r and s.index == LABELS[1]] for r in (1, 2)
    ]
    assert ef_order == [[5, 20], [20, 5]]


def test_result_contains_no_local_paths_or_hostname(result: BenchmarkResult) -> None:
    text = result.model_dump_json()

    assert str(Path.home()) not in text
    assert os.getcwd() not in text
    assert socket.gethostname() not in text


def test_run_restores_faiss_thread_count() -> None:
    faiss.omp_set_num_threads(3)
    try:
        run_benchmark(BenchConfig(**{**TINY, "hnsw": TINY["hnsw"][:1], "ef_search": [5]}))
        assert faiss.omp_get_max_threads() == 3
    finally:
        faiss.omp_set_num_threads(1)


# --- validity checks -----------------------------------------------------------------------


def test_check_search_output_accepts_complete_results() -> None:
    check_search_output(np.arange(6, dtype=np.int64).reshape(2, 3), n_queries=2, k=3)


@pytest.mark.parametrize(
    ("ids", "n_queries", "k", "message"),
    [
        (np.array([[0, 1, -1], [2, 3, 4]]), 2, 3, "missing"),
        (np.arange(6).reshape(2, 3), 2, 4, "shape"),
        (np.arange(6).reshape(2, 3), 3, 3, "shape"),
    ],
    ids=["missing-id", "wrong-k", "wrong-query-count"],
)
def test_check_search_output_rejects_invalid_results(
    ids: np.ndarray, n_queries: int, k: int, message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        check_search_output(ids.astype(np.int64), n_queries=n_queries, k=k)


# --- result file ---------------------------------------------------------------------------


def test_write_and_load_round_trip(result: BenchmarkResult, tmp_path: Path) -> None:
    path = tmp_path / "out" / "benchmark.json"

    write_result(result, path)

    assert load_result(path) == result
    assert [p.name for p in path.parent.iterdir()] == ["benchmark.json"]


def test_load_rejects_another_schema_version(result: BenchmarkResult, tmp_path: Path) -> None:
    path = tmp_path / "benchmark.json"
    data = json.loads(result.model_dump_json())
    data["schema_version"] = 2
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match="schema_version"):
        load_result(path)
