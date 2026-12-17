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
    PRESETS,
    PUBLICATIONS,
    BenchConfig,
    BenchmarkResult,
    StoredDataset,
    SyntheticDataset,
    check_search_output,
    load_result,
    load_vectors,
    run_benchmark,
    write_result,
)
from vecbench.datasets import make_dataset
from vecbench.search import (
    HnswParams,
    IvfParams,
    Searcher,
    SearchResult,
    Vectors,
    make_searcher,
)
from vecbench.store import Manifest, Source, write_dataset

TINY: dict[str, Any] = {
    "preset": "test",
    "dataset": SyntheticDataset(n_base=400, n_queries=30, dim=8, n_clusters=4, spread=0.5, seed=1),
    "k": 5,
    "runs": 5,
    "hnsw": [HnswParams(m=8, ef_construction=20), HnswParams(m=4, ef_construction=10)],
    "ef_search": [5, 20],
    "ivf": [IvfParams(nlist=4)],
    "nprobe": [1, 4],
    "build_threads": 2,
    "search_threads": 1,
}
LABELS = ["Flat (exact)", "HNSW M=8 efC=20", "HNSW M=4 efC=10", "IVF nlist=4"]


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


def test_config_rejects_nprobe_above_smallest_nlist() -> None:
    with pytest.raises(ValidationError, match="between 1 and the smallest nlist"):
        BenchConfig(**{**TINY, "ivf": [IvfParams(nlist=8), IvfParams(nlist=4)], "nprobe": [1, 5]})


def test_config_rejects_nlist_above_base_size() -> None:
    with pytest.raises(ValidationError, match="nlist must not exceed"):
        BenchConfig(**{**TINY, "ivf": [IvfParams(nlist=401)], "nprobe": [1]})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"nprobe": [0, 1]}, "between 1 and the smallest nlist"),
        ({"nprobe": [1, 1]}, "nprobe values must be unique"),
        ({"ivf": [IvfParams(nlist=4), IvfParams(nlist=4)]}, "ivf configurations must be unique"),
        ({"ivf": []}, "ivf"),
        ({"nprobe": []}, "nprobe"),
    ],
    ids=["zero-nprobe", "duplicate-nprobe", "duplicate-ivf", "no-ivf", "no-nprobe"],
)
def test_config_rejects_invalid_ivf_sweeps(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        BenchConfig(**{**TINY, **changes})


# --- result structure ----------------------------------------------------------------------


def test_result_lists_every_index_and_case(result: BenchmarkResult) -> None:
    assert result.schema_version == 3
    assert [i.label for i in result.indexes] == LABELS
    assert [i.kind for i in result.indexes] == ["flat", "hnsw", "hnsw", "ivf"]
    flat, *hnsw, ivf = result.indexes
    assert [(c.ef_search, c.nprobe) for c in flat.searches] == [(None, None)]
    for index in hnsw:
        assert [(c.ef_search, c.nprobe) for c in index.searches] == [(5, None), (20, None)]
    assert [(c.ef_search, c.nprobe) for c in ivf.searches] == [(None, 1), (None, 4)]


def test_every_measurement_has_one_value_per_run(result: BenchmarkResult) -> None:
    for index in result.indexes:
        built = [index.add_seconds, index.build_seconds, index.size_bytes]
        if index.train_seconds is not None:
            built.append(index.train_seconds)
        for m in built:
            assert len(m.values) == 5
        for case in index.searches:
            measured = [
                case.recall_at_k,
                case.missing_ids,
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
    assert flat.missing_ids.values == [0.0] * 5
    assert flat.distance_computations_per_query is None


def test_ivf_cases_report_nprobe_training_and_distances(result: BenchmarkResult) -> None:
    ivf = result.indexes[3]
    one_list, every_list = ivf.searches

    assert (ivf.ivf, ivf.hnsw) == (IvfParams(nlist=4), None)
    assert ivf.train_seconds is not None
    assert all(t >= 0 for t in ivf.train_seconds.values)
    assert one_list.distance_computations_per_query is not None
    assert 4 < one_list.distance_computations_per_query.median < 4 + 400
    # Probing every list compares the query with every centroid and every vector: exact.
    assert every_list.distance_computations_per_query is not None
    assert every_list.distance_computations_per_query.values == [4.0 + 400] * 5
    assert every_list.recall_at_k.values == [1.0] * 5
    assert every_list.missing_ids.values == [0.0] * 5


def test_only_ivf_reports_a_training_time(result: BenchmarkResult) -> None:
    assert [i.train_seconds is not None for i in result.indexes] == [False, False, False, True]


def test_build_seconds_is_train_plus_add_per_run(result: BenchmarkResult) -> None:
    for index in result.indexes:
        train = index.train_seconds.values if index.train_seconds else [0.0] * 5
        expected = [t + a for t, a in zip(train, index.add_seconds.values, strict=True)]

        assert index.build_seconds.values == expected


def test_ivf_empty_results_are_recorded_not_fatal() -> None:
    # About 4 vectors per list: one probed list often holds fewer than k = 5 vectors.
    config = BenchConfig(
        **{
            **TINY,
            "hnsw": [HnswParams(m=8, ef_construction=20)],
            "ef_search": [5],
            "ivf": [IvfParams(nlist=100)],
            "nprobe": [1, 100],
        }
    )

    one_list, every_list = run_benchmark(config).indexes[-1].searches

    slots = 30 * 5
    assert one_list.missing_ids.median > 0
    # Empty slots count as misses: recall cannot exceed the share of filled slots.
    assert one_list.recall_at_k.median <= 1 - one_list.missing_ids.median / slots
    assert every_list.missing_ids.values == [0.0] * 5
    assert every_list.recall_at_k.values == [1.0] * 5


def test_run_stops_when_hnsw_returns_a_missing_id(monkeypatch: pytest.MonkeyPatch) -> None:
    real_make_searcher = make_searcher

    def make_searcher_with_a_hole(index: faiss.Index, **params: Any) -> Searcher:
        search = real_make_searcher(index, **params)
        if params.get("ef_search") is None:
            return search

        def with_a_hole(queries: Vectors) -> SearchResult:
            result = search(queries)
            result.ids[0, 0] = -1
            return result

        return with_a_hole

    monkeypatch.setattr("vecbench.bench.make_searcher", make_searcher_with_a_hole)

    with pytest.raises(RuntimeError, match="missing"):
        run_benchmark(BenchConfig(**TINY))


def test_hnsw_cases_report_recall_and_distance_computations(result: BenchmarkResult) -> None:
    for index in [i for i in result.indexes if i.kind == "hnsw"]:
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
    flat, hnsw_m8, _, ivf = result.indexes

    assert result.raw_vector_bytes == 400 * 8 * 4
    assert flat.size_bytes.median >= result.raw_vector_bytes
    assert hnsw_m8.size_bytes.median > flat.size_bytes.median
    # IVF stores every vector with its 8-byte id, plus the centroids.
    assert ivf.size_bytes.median >= result.raw_vector_bytes + 400 * 8 + 4 * 8 * 4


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
    assert len(steps) == 5 * (1 + 2 * 2 + 2)

    first_index_per_round = [next(s.index for s in steps if s.round == r) for r in range(1, 6)]
    assert first_index_per_round == [LABELS[(r - 1) % 4] for r in range(1, 6)]

    ef_order = [
        [s.ef_search for s in steps if s.round == r and s.index == LABELS[1]] for r in (1, 2)
    ]
    assert ef_order == [[5, 20], [20, 5]]
    nprobe_order = [
        [s.nprobe for s in steps if s.round == r and s.index == LABELS[3]] for r in (1, 2)
    ]
    assert nprobe_order == [[1, 4], [4, 1]]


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
    ids = np.arange(6, dtype=np.int64).reshape(2, 3)

    assert check_search_output(ids, n_queries=2, k=3) == 0


def test_check_search_output_counts_missing_ids_when_allowed() -> None:
    ids = np.array([[0, -1, -1], [2, 3, -1]], dtype=np.int64)

    assert check_search_output(ids, n_queries=2, k=3, allow_missing=True) == 3


def test_check_search_output_checks_the_shape_even_when_missing_ids_are_allowed() -> None:
    ids = np.array([[0, -1, -1]], dtype=np.int64)

    with pytest.raises(RuntimeError, match="shape"):
        check_search_output(ids, n_queries=2, k=3, allow_missing=True)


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


@pytest.mark.parametrize("version", [1, 2])
def test_load_rejects_older_schema_versions(
    result: BenchmarkResult, tmp_path: Path, version: int
) -> None:
    path = tmp_path / "benchmark.json"
    data = json.loads(result.model_dump_json())
    data["schema_version"] = version
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match="schema_version"):
        load_result(path)


@pytest.mark.parametrize(
    ("index", "changes", "message"),
    [
        (0, {"kind": "ivf"}, "build parameters"),
        (1, {"ivf": {"nlist": 4}}, "build parameters"),
        (3, {"train_seconds": None}, "train_seconds"),
        (0, {"train_seconds": {"median": 1, "min": 1, "max": 1, "values": [1]}}, "train_seconds"),
        (3, {"searches": [{"ef_search": 5}]}, "search parameter"),
        (1, {"searches": [{"nprobe": 1}]}, "search parameter"),
    ],
    ids=[
        "flat-as-ivf",
        "hnsw-with-ivf",
        "ivf-without-training",
        "flat-with-training",
        "ivf-with-ef-search",
        "hnsw-with-nprobe",
    ],
)
def test_load_rejects_parameters_that_do_not_match_the_index_kind(
    result: BenchmarkResult, tmp_path: Path, index: int, changes: dict[str, Any], message: str
) -> None:
    data = json.loads(result.model_dump_json())
    target = data["indexes"][index]
    for key, value in changes.items():
        if key == "searches":
            target["searches"][0].update(value[0])
        else:
            target[key] = value
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match=message):
        load_result(path)


# --- datasets --------------------------------------------------------------------------------

PRIVATE = Source(kind="test-import", origin="s3vectors://secret-bucket/index", public=False)
PUBLIC = Source(
    kind="ann-benchmarks",
    origin="tiny-angular",
    public=True,
    url="http://example.org/tiny-angular.hdf5",
    license="PDDL-1.0",
)


def _store(root: Path, name: str, *, source: Source = PRIVATE, dim: int = 6) -> Manifest:
    data = make_dataset(n_base=300, n_queries=20, dim=dim, n_clusters=4, spread=0.5, seed=5)
    return write_dataset(root, name, data.base, data.queries, source=source)


def _stored_config(manifest: Manifest, **changes: Any) -> BenchConfig:
    dataset = StoredDataset(
        name=manifest.name,
        sha256=manifest.sha256,
        n_base=manifest.n_base,
        n_queries=manifest.n_queries,
        seed=0,
    )
    return BenchConfig(**{**TINY, "dataset": dataset.model_copy(update=changes)})


def test_synthetic_result_describes_its_dataset(result: BenchmarkResult) -> None:
    info = result.dataset

    assert info.source == "synthetic"
    assert (info.n_base, info.n_queries, info.dim) == (400, 30, 8)
    assert "4 clusters" in info.description
    assert (info.sha256, info.url, info.license, info.origin) == (None, None, None, None)


def test_run_benchmark_on_a_stored_dataset(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "tiny", source=PUBLIC)

    result = run_benchmark(_stored_config(manifest), data_root=tmp_path)

    info = result.dataset
    assert (info.n_base, info.n_queries, info.dim) == (300, 20, 6)
    assert (info.stored_n_base, info.stored_n_queries) == (300, 20)
    assert info.sha256 == manifest.sha256
    assert (info.source, info.origin) == ("ann-benchmarks", "tiny-angular")
    assert (info.url, info.license) == (PUBLIC.url, "PDDL-1.0")
    assert result.raw_vector_bytes == 300 * 6 * 4
    flat = result.indexes[0].searches[0]
    assert flat.recall_at_k.values == [1.0] * 5
    # Probing every IVF list is exact search on the stored vectors.
    assert result.indexes[3].searches[1].recall_at_k.values == [1.0] * 5


def test_result_never_names_a_private_origin(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "mine")

    result = run_benchmark(_stored_config(manifest), data_root=tmp_path)

    assert "secret-bucket" not in result.model_dump_json()
    assert result.dataset.origin is None
    assert result.dataset.source == "test-import"
    assert "mine" in result.dataset.description


def test_stored_subset_is_a_seeded_sample(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "sub")
    stored = make_dataset(n_base=300, n_queries=20, dim=6, n_clusters=4, spread=0.5, seed=5)
    rows = {row.tobytes() for row in stored.base}

    def load(seed: int) -> np.ndarray[Any, Any]:
        dataset = _stored_config(manifest, n_base=200, n_queries=10, seed=seed).dataset
        loaded = load_vectors(dataset, data_root=tmp_path)
        assert (loaded.info.n_base, loaded.info.stored_n_base) == (200, 300)
        assert loaded.queries.shape == (10, 6)
        return loaded.base

    first, again, other = load(0), load(0), load(1)

    assert {row.tobytes() for row in first} <= rows
    assert len({row.tobytes() for row in first}) == 200
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    # A prefix would keep the source's order bias (GloVe is sorted by word frequency).
    assert not np.array_equal(first, stored.base[:200])


def test_stored_subset_larger_than_the_stored_set_is_rejected(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "small")

    with pytest.raises(ValueError, match="holds 300 base vectors"):
        run_benchmark(_stored_config(manifest, n_base=301), data_root=tmp_path)


def test_bench_refuses_a_dataset_with_another_hash(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "pinned")

    with pytest.raises(ValueError, match=r"expected 0{64}$"):
        run_benchmark(_stored_config(manifest, sha256="0" * 64), data_root=tmp_path)


def test_bench_refuses_a_dataset_changed_after_import(tmp_path: Path) -> None:
    manifest = _store(tmp_path, "edited")
    np.save(tmp_path / "edited" / "queries.npy", np.ones((20, 6), dtype=np.float32))

    with pytest.raises(ValueError, match="changed after the import"):
        run_benchmark(_stored_config(manifest), data_root=tmp_path)


def test_bench_on_a_missing_dataset_names_it(tmp_path: Path) -> None:
    manifest = _store(tmp_path / "elsewhere", "absent")

    with pytest.raises(FileNotFoundError, match="absent"):
        run_benchmark(_stored_config(manifest), data_root=tmp_path)


@pytest.mark.parametrize(("k", "tied"), [(5, 20), (4, 0)])
def test_queries_with_a_tie_at_rank_k_are_counted(tmp_path: Path, k: int, tied: int) -> None:
    # Every vector twice: exact ranks come in equal pairs (1-2, 3-4, 5-6), so the k-th and
    # (k+1)-th scores are equal for odd k and differ for even k.
    once = make_dataset(n_base=150, n_queries=20, dim=6, n_clusters=4, spread=0.5, seed=5)
    manifest = write_dataset(
        tmp_path, "twice", np.vstack([once.base, once.base]), once.queries, source=PRIVATE
    )
    config = _stored_config(manifest)
    config = BenchConfig(**{**config.model_dump(), "k": k, "ef_search": [5, 20]})

    result = run_benchmark(config, data_root=tmp_path)

    assert result.tied_queries == tied


def test_every_publication_names_a_preset_and_its_own_files() -> None:
    assert all(p.preset in PRESETS for p in PUBLICATIONS)
    assert len({p.result_file for p in PUBLICATIONS}) == len(PUBLICATIONS)
    assert len({p.charts for p in PUBLICATIONS}) == len(PUBLICATIONS)
    # Published result files keep their paths: the synthetic result predates the others.
    assert {p.preset: p.result_file for p in PUBLICATIONS}["full"] == "benchmark.json"
