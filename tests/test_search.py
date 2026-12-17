import math

import faiss
import numpy as np
import pytest
from numpy.typing import NDArray

from vecbench.datasets import make_dataset
from vecbench.search import (
    HnswParams,
    IvfParams,
    Metric,
    Vectors,
    build_index,
    check_search_output,
    make_searcher,
    mean_distance_computations,
    normalize_rows,
    prepare,
)

K = 10


def overlap(a: NDArray[np.int64], b: NDArray[np.int64]) -> float:
    """Mean fraction of shared ids per row. Written here, independent of vecbench.metrics."""
    return float(np.mean([len(set(x) & set(y)) / a.shape[1] for x, y in zip(a, b, strict=True)]))


def clustered(metric: Metric, n: int = 2000, dim: int = 16) -> tuple[Vectors, Vectors]:
    data = make_dataset(n_base=n, n_queries=40, dim=dim, n_clusters=8, spread=0.5, seed=3)
    return prepare(data.base, metric), prepare(data.queries, metric)


def uniform_sphere(n: int, dim: int, seed: int) -> Vectors:
    x = np.random.default_rng(seed).standard_normal((n, dim))
    return prepare(x, Metric.COSINE)


# --- normalization and preparation ---------------------------------------------------------


def test_normalize_rows_gives_unit_norm_and_keeps_direction() -> None:
    out = normalize_rows(np.array([[3.0, 4.0], [0.0, -2.0]]))

    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, -1.0]], atol=1e-7)


def test_normalize_rows_on_random_data_gives_unit_norm() -> None:
    x = np.random.default_rng(0).standard_normal((100, 64)) * 50

    norms = np.linalg.norm(normalize_rows(x), axis=1)

    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, 2.0], [0.0, 0.0]]),
        np.array([[1.0, math.nan]]),
        np.array([[1.0, math.inf]]),
        np.array([1.0, 2.0]),
    ],
    ids=["zero-row", "nan", "inf", "one-dimensional"],
)
def test_normalize_rows_rejects_invalid_rows(bad: NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match=r"zero|finite|2-D"):
        normalize_rows(bad)


def test_prepare_cosine_normalizes_and_l2_keeps_values() -> None:
    x = np.array([[3.0, 4.0]])

    np.testing.assert_allclose(prepare(x, Metric.COSINE), [[0.6, 0.8]], atol=1e-7)
    np.testing.assert_allclose(prepare(x, Metric.L2), [[3.0, 4.0]])
    assert prepare(x, Metric.L2).dtype == np.float32


@pytest.mark.parametrize(
    "bad",
    [np.array([[1, 2]]), np.array([[1.0, math.nan]]), np.zeros((2, 3, 4))],
    ids=["integer-dtype", "nan", "three-dimensional"],
)
def test_prepare_rejects_invalid_input(bad: NDArray[np.generic]) -> None:
    with pytest.raises(ValueError, match=r"float|finite|2-D"):
        prepare(bad, Metric.L2)


# --- exact search ----------------------------------------------------------------------------


def test_flat_cosine_matches_numpy_brute_force() -> None:
    base, queries = clustered(Metric.COSINE)
    sims = queries.astype(np.float64) @ base.astype(np.float64).T
    expected_ids = np.argsort(-sims, axis=1, kind="stable")[:, :K]

    result = make_searcher(build_index(base, Metric.COSINE).index, k=K)(queries)

    np.testing.assert_array_equal(result.ids, expected_ids)
    np.testing.assert_allclose(
        result.distances, np.take_along_axis(sims, expected_ids, axis=1), atol=1e-5
    )


def test_flat_l2_matches_numpy_brute_force() -> None:
    base, queries = clustered(Metric.L2)
    diff = queries.astype(np.float64)[:, None, :] - base.astype(np.float64)[None, :, :]
    sq = np.einsum("qnd,qnd->qn", diff, diff)
    expected_ids = np.argsort(sq, axis=1, kind="stable")[:, :K]

    result = make_searcher(build_index(base, Metric.L2).index, k=K)(queries)

    np.testing.assert_array_equal(result.ids, expected_ids)
    np.testing.assert_allclose(
        result.distances, np.take_along_axis(sq, expected_ids, axis=1), rtol=1e-4, atol=1e-6
    )


# --- approximate search ----------------------------------------------------------------------


def test_hnsw_matches_exact_at_high_ef_search() -> None:
    base, queries = clustered(Metric.COSINE)
    exact = make_searcher(build_index(base, Metric.COSINE).index, k=K)(queries)
    hnsw = build_index(base, Metric.COSINE, HnswParams(m=16, ef_construction=100)).index

    approx = make_searcher(hnsw, k=K, ef_search=256)(queries)

    assert overlap(approx.ids, exact.ids) >= 0.99


def test_hnsw_recall_rises_with_ef_search() -> None:
    base, queries = uniform_sphere(5000, 32, seed=1), uniform_sphere(100, 32, seed=2)
    exact = make_searcher(build_index(base, Metric.COSINE).index, k=K)(queries)
    hnsw = build_index(base, Metric.COSINE, HnswParams(m=4, ef_construction=8)).index

    low = overlap(make_searcher(hnsw, k=K, ef_search=K)(queries).ids, exact.ids)
    high = overlap(make_searcher(hnsw, k=K, ef_search=256)(queries).ids, exact.ids)

    assert low < 0.5
    assert high > low + 0.2


def test_hnsw_build_and_search_are_deterministic() -> None:
    base, queries = clustered(Metric.COSINE)
    params = HnswParams(m=8, ef_construction=40)

    first = make_searcher(build_index(base, Metric.COSINE, params).index, k=K, ef_search=32)
    second = make_searcher(build_index(base, Metric.COSINE, params).index, k=K, ef_search=32)

    np.testing.assert_array_equal(first(queries).ids, second(queries).ids)


def test_distance_computations_grow_with_ef_search() -> None:
    base, queries = clustered(Metric.COSINE)
    hnsw = build_index(base, Metric.COSINE, HnswParams(m=8, ef_construction=40)).index

    low = mean_distance_computations(hnsw, queries, k=K, ef_search=16)
    high = mean_distance_computations(hnsw, queries, k=K, ef_search=256)

    assert 0 < low < high < len(base)


def test_build_index_reports_size_and_add_time() -> None:
    base, _ = clustered(Metric.L2)

    built = build_index(base, Metric.L2, HnswParams(m=8, ef_construction=40))

    assert built.index.ntotal == len(base)
    assert built.add_seconds >= 0


# --- IVF -------------------------------------------------------------------------------------


def test_ivf_with_every_list_probed_matches_exact() -> None:
    base, queries = clustered(Metric.COSINE)
    sims = queries.astype(np.float64) @ base.astype(np.float64).T
    expected_ids = np.argsort(-sims, axis=1, kind="stable")[:, :K]
    ivf = build_index(base, Metric.COSINE, IvfParams(nlist=16)).index

    result = make_searcher(ivf, k=K, nprobe=16)(queries)

    np.testing.assert_array_equal(np.sort(result.ids, axis=1), np.sort(expected_ids, axis=1))


def test_ivf_recall_rises_with_nprobe() -> None:
    base, queries = uniform_sphere(5000, 32, seed=1), uniform_sphere(100, 32, seed=2)
    exact = make_searcher(build_index(base, Metric.COSINE).index, k=K)(queries)
    ivf = build_index(base, Metric.COSINE, IvfParams(nlist=64)).index

    low = overlap(make_searcher(ivf, k=K, nprobe=1)(queries).ids, exact.ids)
    high = overlap(make_searcher(ivf, k=K, nprobe=16)(queries).ids, exact.ids)

    assert low < 0.5
    assert high > low + 0.2


def test_ivf_build_times_training_and_adding() -> None:
    base, _ = clustered(Metric.L2)

    ivf = build_index(base, Metric.L2, IvfParams(nlist=16))

    assert ivf.index.is_trained
    assert ivf.index.ntotal == len(base)
    assert ivf.train_seconds is not None
    assert ivf.train_seconds >= 0
    assert ivf.add_seconds >= 0


def test_only_ivf_reports_a_training_time() -> None:
    base, _ = clustered(Metric.L2)

    flat = build_index(base, Metric.L2)
    hnsw = build_index(base, Metric.L2, HnswParams(m=8, ef_construction=40))

    assert flat.train_seconds is None
    assert hnsw.train_seconds is None


def test_ivf_build_and_search_are_deterministic() -> None:
    # Unclustered data, so the k-means cells depend on the seeded start. 2,000 points for 4
    # lists, so FAISS trains on a seeded sample of 256 points per list.
    base, queries = uniform_sphere(2000, 16, seed=4), uniform_sphere(50, 16, seed=5)
    params = IvfParams(nlist=4)

    first = make_searcher(build_index(base, Metric.COSINE, params).index, k=K, nprobe=1)
    second = make_searcher(build_index(base, Metric.COSINE, params).index, k=K, nprobe=1)

    np.testing.assert_array_equal(first(queries).ids, second(queries).ids)


def test_ivf_distance_computations_count_centroids_and_probed_vectors() -> None:
    base, queries = clustered(Metric.COSINE)
    ivf = build_index(base, Metric.COSINE, IvfParams(nlist=16)).index

    every_list = mean_distance_computations(ivf, queries, k=K, nprobe=16)
    one_list = mean_distance_computations(ivf, queries, k=K, nprobe=1)

    assert every_list == 16 + len(base)
    assert 16 < one_list < every_list


def test_distance_computations_reject_a_flat_index() -> None:
    base, queries = clustered(Metric.COSINE, n=200)
    flat = build_index(base, Metric.COSINE).index

    with pytest.raises(ValueError, match="HNSW and IVF indexes only"):
        mean_distance_computations(flat, queries, k=K)


@pytest.mark.parametrize("nlist", [0, -3])
def test_ivf_params_reject_invalid_values(nlist: int) -> None:
    with pytest.raises(ValueError, match="nlist must be >= 1"):
        IvfParams(nlist=nlist)


# --- invalid input ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_indexes() -> dict[str, faiss.Index]:
    base, _ = clustered(Metric.L2, n=50, dim=4)
    return {
        "flat": build_index(base, Metric.L2).index,
        "hnsw": build_index(base, Metric.L2, HnswParams(m=4, ef_construction=16)).index,
        "ivf": build_index(base, Metric.L2, IvfParams(nlist=1)).index,
    }


@pytest.mark.parametrize(
    ("which", "k", "ef_search", "nprobe", "message"),
    [
        ("flat", 0, None, None, "k must be"),
        ("flat", 51, None, None, "k must be"),
        ("flat", 5, 10, None, "ef_search applies only to HNSW"),
        ("flat", 5, None, 1, "nprobe applies only to IVF"),
        ("hnsw", 5, None, None, "ef_search is required"),
        ("hnsw", 5, 4, None, "ef_search must be >= k"),
        ("hnsw", 5, 0, None, "ef_search must be >= k"),
        ("hnsw", 5, 16, 1, "nprobe applies only to IVF"),
        ("ivf", 5, None, None, "nprobe is required"),
        ("ivf", 5, None, 0, r"nprobe must be between 1 and nlist \(1\)"),
        ("ivf", 5, None, 2, r"nprobe must be between 1 and nlist \(1\)"),
        ("ivf", 5, 16, 1, "ef_search applies only to HNSW"),
    ],
)
def test_make_searcher_rejects_invalid_parameters(
    small_indexes: dict[str, faiss.Index],
    which: str,
    k: int,
    ef_search: int | None,
    nprobe: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        make_searcher(small_indexes[which], k=k, ef_search=ef_search, nprobe=nprobe)


def test_searcher_rejects_wrong_query_dimension(small_indexes: dict[str, faiss.Index]) -> None:
    search = make_searcher(small_indexes["flat"], k=3)

    with pytest.raises(ValueError, match="dimension"):
        search(prepare(np.ones((2, 5)), Metric.L2))


@pytest.mark.parametrize(("m", "ef_construction"), [(1, 40), (16, 0)])
def test_hnsw_params_reject_invalid_values(m: int, ef_construction: int) -> None:
    with pytest.raises(ValueError, match=r"m must be|ef_construction must be"):
        HnswParams(m=m, ef_construction=ef_construction)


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
