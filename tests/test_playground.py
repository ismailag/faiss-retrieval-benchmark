from dataclasses import fields

import faiss
import numpy as np
import pytest

from vecbench.playground import (
    DEFAULTS,
    LIMITS,
    MIN_POINTS_PER_CELL,
    TIMING_REPEATS,
    HnswSearch,
    IvfSearch,
    PlaygroundDataset,
    compare,
    generate,
)
from vecbench.search import HnswParams, IvfParams, Metric, build_index, prepare

SPEC = PlaygroundDataset(seed=7, n_points=2000, n_clusters=8, spread=0.15)
WEAK = HnswParams(m=2, ef_construction=4)
STRONG = HnswParams(m=16, ef_construction=100)
GRID = [(x, y) for x in np.linspace(-1.0, 1.0, 7) for y in np.linspace(-1.0, 1.0, 7)]


def hnsw(params: HnswParams, ef_search: int) -> HnswSearch:
    return HnswSearch(params=params, ef_search=ef_search)


def ivf(nlist: int, nprobe: int) -> IvfSearch:
    return IvfSearch(params=IvfParams(nlist=nlist), nprobe=nprobe)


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

    result = compare(SPEC, query, k=10, approx=hnsw(STRONG, 50))

    assert result.exact.ids == expected.tolist()
    np.testing.assert_allclose(result.exact.distances, dist[expected], rtol=1e-5, atol=1e-6)


def test_neighbor_sets_partition_exactly() -> None:
    results = [compare(SPEC, q, k=10, approx=hnsw(WEAK, 10)) for q in GRID]

    assert any(r.missed_ids for r in results), "the weak graph should miss some neighbors"
    for r in results:
        exact, approx = set(r.exact.ids), set(r.approx.ids)
        assert set(r.matched_ids) == exact & approx
        assert set(r.missed_ids) == exact - approx
        assert set(r.incorrect_ids) == approx - exact
        assert len(r.missed_ids) == len(r.incorrect_ids)
        assert r.recall == len(r.matched_ids) / 10


def test_strong_settings_find_every_neighbor() -> None:
    results = [compare(SPEC, q, k=10, approx=hnsw(STRONG, 100)) for q in GRID[::6]]

    assert all(r.recall == 1.0 for r in results)
    assert all(r.missed_ids == [] and r.incorrect_ids == [] for r in results)
    assert all(r.cells is None and r.empty_slots == 0 for r in results)


def test_approximate_distances_are_never_below_exact_kth_distance() -> None:
    r = compare(SPEC, (0.3, 0.3), k=10, approx=hnsw(WEAK, 10))

    assert min(r.approx.distances) >= r.exact.distances[0] - 1e-6
    assert r.exact.distances == sorted(r.exact.distances)


def test_compare_reports_a_timing_summary() -> None:
    r = compare(SPEC, (0.0, 0.0), k=5, approx=hnsw(STRONG, 20))

    assert r.repeats == TIMING_REPEATS
    for summary in (r.exact_us, r.approx_us):
        assert 0 < summary.min <= summary.median <= summary.max


# --- IVF -------------------------------------------------------------------------------------


def test_ivf_with_every_cell_scanned_matches_exact() -> None:
    results = [compare(SPEC, q, k=10, approx=ivf(16, 16)) for q in GRID[::6]]

    assert all(r.recall == 1.0 and r.empty_slots == 0 for r in results)
    assert all(r.approx.ids == r.exact.ids for r in results)


def test_ivf_result_equals_exact_search_over_the_scanned_cells() -> None:
    base = generate(SPEC).base.astype(np.float64)
    for query in GRID[::4]:
        r = compare(SPEC, query, k=10, approx=ivf(32, 2))
        assert r.cells is not None
        scanned = np.flatnonzero(np.isin(r.cells.cell_of_point, r.cells.searched_cells))
        dist = np.linalg.norm(base[scanned] - np.array(query), axis=1)
        expected = scanned[np.argsort(dist, kind="stable")[:10]]

        assert sorted(r.approx.ids) == sorted(expected.tolist())


def test_ivf_cells_match_the_lists_faiss_stores() -> None:
    r = compare(SPEC, (0.2, -0.3), k=10, approx=ivf(32, 3))
    index = build_index(prepare(generate(SPEC).base, Metric.L2), Metric.L2, IvfParams(32)).index
    assert isinstance(index, faiss.IndexIVF)
    assert index.invlists is not None
    stored = [index.invlists.list_size(cell) for cell in range(32)]

    assert r.cells is not None
    assert len(r.cells.cell_of_point) == SPEC.n_points
    assert np.bincount(r.cells.cell_of_point, minlength=32).tolist() == stored


def test_ivf_scans_the_cells_nearest_to_the_query() -> None:
    query = (0.2, -0.3)

    r = compare(SPEC, query, k=10, approx=ivf(32, 3))

    assert r.cells is not None
    centers = np.array(r.cells.centroids)
    assert centers.shape == (32, 2)
    nearest = np.argsort(np.linalg.norm(centers - np.array(query), axis=1), kind="stable")
    assert r.cells.searched_cells == nearest[:3].tolist()
    scanned_points = sum(cell in r.cells.searched_cells for cell in r.cells.cell_of_point)
    assert r.cells.points_compared == 32 + scanned_points


def test_ivf_empty_slots_are_counted() -> None:
    # About 40 points per cell: one scanned cell often holds fewer than k = 50 points.
    results = [compare(SPEC, q, k=50, approx=ivf(50, 1)) for q in GRID]

    with_empty = [r for r in results if r.empty_slots]
    assert with_empty, "small cells should leave some result slots empty"
    for r in with_empty:
        assert len(r.approx.ids) == len(r.approx.distances) == 50 - r.empty_slots
        assert len(r.missed_ids) == len(r.incorrect_ids) + r.empty_slots
        assert r.recall == len(r.matched_ids) / 50


def test_ivf_compare_is_deterministic() -> None:
    first = compare(SPEC, (0.1, 0.4), k=10, approx=ivf(32, 2))
    second = compare(SPEC, (0.1, 0.4), k=10, approx=ivf(32, 2))

    assert (first.approx, first.cells) == (second.approx, second.cells)


# --- 3-D ------------------------------------------------------------------------------------

SPEC_3D = PlaygroundDataset(seed=7, n_points=2000, n_clusters=8, spread=0.15, dim=3)
GRID_3D = [(x, y, z) for x in (-0.6, 0.0, 0.6) for y in (-0.6, 0.0, 0.6) for z in (-0.6, 0.0, 0.6)]


def test_generate_3d_points() -> None:
    first, second = generate(SPEC_3D), generate(SPEC_3D)

    assert first.base.shape == (2000, 3)
    assert np.array_equal(first.base, second.base)


def test_exact_neighbors_match_numpy_brute_force_in_3d() -> None:
    query = (0.1, -0.2, 0.3)
    base = generate(SPEC_3D).base.astype(np.float64)
    dist = np.linalg.norm(base - np.array(query), axis=1)
    expected = np.argsort(dist, kind="stable")[:10]

    result = compare(SPEC_3D, query, k=10, approx=hnsw(STRONG, 50))

    assert result.exact.ids == expected.tolist()
    np.testing.assert_allclose(result.exact.distances, dist[expected], rtol=1e-5, atol=1e-6)
    assert result.recall == 1.0


def test_weak_graph_misses_neighbors_in_3d() -> None:
    results = [compare(SPEC_3D, q, k=10, approx=hnsw(WEAK, 10)) for q in GRID_3D]

    assert any(r.missed_ids for r in results)
    for r in results:
        assert set(r.missed_ids) == set(r.exact.ids) - set(r.approx.ids)


def test_ivf_cells_and_scanned_points_in_3d() -> None:
    query = (0.2, -0.3, 0.1)
    base = generate(SPEC_3D).base.astype(np.float64)

    r = compare(SPEC_3D, query, k=10, approx=ivf(32, 2))

    assert r.cells is not None
    centers = np.array(r.cells.centroids)
    assert centers.shape == (32, 3)
    nearest = np.argsort(np.linalg.norm(centers - np.array(query), axis=1), kind="stable")
    assert r.cells.searched_cells == nearest[:2].tolist()
    scanned = np.flatnonzero(np.isin(r.cells.cell_of_point, r.cells.searched_cells))
    dist = np.linalg.norm(base[scanned] - np.array(query), axis=1)
    assert sorted(r.approx.ids) == sorted(scanned[np.argsort(dist, kind="stable")[:10]].tolist())


@pytest.mark.parametrize(
    ("spec", "query"),
    [(SPEC, (0.0, 0.0, 0.0)), (SPEC_3D, (0.0, 0.0)), (SPEC_3D, (0.0, 0.0, 0.0, 0.0))],
    ids=["3-d-query-on-2-d", "2-d-query-on-3-d", "4-d-query-on-3-d"],
)
def test_compare_rejects_a_query_of_another_dimension(
    spec: PlaygroundDataset, query: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match=f"{len(query)} coordinates"):
        compare(spec, query, k=5, approx=hnsw(STRONG, 20))


@pytest.mark.parametrize("dim", [1, 4])
def test_dataset_rejects_an_unsupported_dimension(dim: int) -> None:
    with pytest.raises(ValueError, match="dim"):
        PlaygroundDataset(seed=1, n_points=200, n_clusters=2, spread=0.1, dim=dim)


# --- invalid input and limits ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "approx", "message"),
    [
        (10, hnsw(STRONG, 5), "ef_search must be >= k"),
        (2001, hnsw(STRONG, 2001), "k must be between"),
        (10, ivf(16, 17), "nprobe must be between 1 and nlist"),
    ],
    ids=["ef-below-k", "k-above-points", "nprobe-above-nlist"],
)
def test_compare_rejects_invalid_parameters(
    k: int, approx: HnswSearch | IvfSearch, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compare(SPEC, (0.0, 0.0), k=k, approx=approx)


def test_compare_rejects_non_finite_query() -> None:
    with pytest.raises(ValueError, match="finite"):
        compare(SPEC, (float("nan"), 0.0), k=5, approx=hnsw(STRONG, 20))


def test_defaults_lie_within_limits() -> None:
    limited = [f.name for f in fields(LIMITS)]
    assert set(limited) <= {f.name for f in fields(DEFAULTS)}
    for name in limited:
        bounds = getattr(LIMITS, name)
        assert bounds.min <= getattr(DEFAULTS, name) <= bounds.max, name
    assert DEFAULTS.ef_search >= DEFAULTS.k
    assert DEFAULTS.nprobe <= DEFAULTS.nlist
    assert DEFAULTS.nlist * MIN_POINTS_PER_CELL <= DEFAULTS.n_points


def test_nlist_limit_fits_the_largest_dataset() -> None:
    assert LIMITS.nlist.max * MIN_POINTS_PER_CELL <= LIMITS.n_points.max
    assert LIMITS.nprobe.max <= LIMITS.nlist.max


def test_k_limit_never_exceeds_the_smallest_dataset() -> None:
    assert LIMITS.k.max <= LIMITS.n_points.min
