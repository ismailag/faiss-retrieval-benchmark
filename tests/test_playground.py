import numpy as np
import pytest

from vecbench.playground import (
    DEFAULTS,
    LIMITS,
    TIMING_REPEATS,
    PlaygroundDataset,
    compare,
    generate,
)
from vecbench.search import HnswParams

SPEC = PlaygroundDataset(seed=7, n_points=2000, n_clusters=8, spread=0.15)
WEAK = HnswParams(m=2, ef_construction=4)
STRONG = HnswParams(m=16, ef_construction=100)
GRID = [(x, y) for x in np.linspace(-1.0, 1.0, 7) for y in np.linspace(-1.0, 1.0, 7)]


def test_generate_is_deterministic_2d_points() -> None:
    first, second = generate(SPEC), generate(SPEC)

    assert first.base.shape == (2000, 2)
    assert first.base_clusters.shape == (2000,)
    assert np.array_equal(first.base, second.base)
    assert not np.array_equal(first.base, generate(PlaygroundDataset(8, 2000, 8, 0.15)).base)


def test_exact_neighbors_match_numpy_brute_force() -> None:
    query = (0.1, -0.2)
    base = generate(SPEC).base.astype(np.float64)
    dist = np.linalg.norm(base - np.array(query), axis=1)
    expected = np.argsort(dist, kind="stable")[:10]

    result = compare(SPEC, query, k=10, hnsw=STRONG, ef_search=50)

    assert result.exact.ids == expected.tolist()
    np.testing.assert_allclose(result.exact.distances, dist[expected], rtol=1e-5, atol=1e-6)


def test_neighbor_sets_partition_exactly() -> None:
    results = [compare(SPEC, q, k=10, hnsw=WEAK, ef_search=10) for q in GRID]

    assert any(r.missed_ids for r in results), "the weak graph should miss some neighbors"
    for r in results:
        exact, approx = set(r.exact.ids), set(r.approx.ids)
        assert set(r.matched_ids) == exact & approx
        assert set(r.missed_ids) == exact - approx
        assert set(r.incorrect_ids) == approx - exact
        assert len(r.missed_ids) == len(r.incorrect_ids)
        assert r.recall == len(r.matched_ids) / 10


def test_strong_settings_find_every_neighbor() -> None:
    results = [compare(SPEC, q, k=10, hnsw=STRONG, ef_search=100) for q in GRID[::6]]

    assert all(r.recall == 1.0 for r in results)
    assert all(r.missed_ids == [] and r.incorrect_ids == [] for r in results)


def test_approximate_distances_are_never_below_exact_kth_distance() -> None:
    r = compare(SPEC, (0.3, 0.3), k=10, hnsw=WEAK, ef_search=10)

    assert min(r.approx.distances) >= r.exact.distances[0] - 1e-6
    assert r.exact.distances == sorted(r.exact.distances)


def test_compare_reports_a_timing_summary() -> None:
    r = compare(SPEC, (0.0, 0.0), k=5, hnsw=STRONG, ef_search=20)

    assert r.repeats == TIMING_REPEATS
    for summary in (r.exact_us, r.approx_us):
        assert 0 < summary.min <= summary.median <= summary.max


@pytest.mark.parametrize(
    ("k", "ef_search", "message"),
    [(10, 5, "ef_search must be >= k"), (2001, 2001, "k must be between")],
)
def test_compare_rejects_invalid_parameters(k: int, ef_search: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compare(SPEC, (0.0, 0.0), k=k, hnsw=STRONG, ef_search=ef_search)


def test_compare_rejects_non_finite_query() -> None:
    with pytest.raises(ValueError, match="finite"):
        compare(SPEC, (float("nan"), 0.0), k=5, hnsw=STRONG, ef_search=20)


def test_defaults_lie_within_limits() -> None:
    assert set(LIMITS) <= set(DEFAULTS)
    for name, bounds in LIMITS.items():
        assert bounds.min <= DEFAULTS[name] <= bounds.max, name
    assert DEFAULTS["ef_search"] >= DEFAULTS["k"]


def test_k_limit_never_exceeds_the_smallest_dataset() -> None:
    assert LIMITS["k"].max <= LIMITS["n_points"].min
