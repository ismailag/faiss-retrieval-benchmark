import dataclasses
import os
from dataclasses import fields
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest
from numpy.typing import NDArray

from vecbench import playground
from vecbench.datasets import make_dataset
from vecbench.playground import (
    DEFAULTS,
    LIMITS,
    QUALITY_QUERIES,
    QUERY_DOTS,
    STORED_DEFAULTS,
    STORED_LIMITS,
    TIMING_REPEATS,
    HnswSearch,
    IvfSearch,
    PlaygroundDataset,
    StoredPlayground,
    compare,
    compare_stored,
    generate,
    query_vector_at,
    stored_preservation,
    stored_view,
)
from vecbench.projection import FittedMap
from vecbench.projection_quality import evaluate
from vecbench.retrieval import MAX_SEARCHED
from vecbench.search import (
    MIN_POINTS_PER_CELL,
    HnswParams,
    IvfParams,
    Metric,
    Vectors,
    build_index,
    normalize_rows,
    prepare,
)
from vecbench.store import Source, StoredDatasetError, load_dataset, write_dataset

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
    np.testing.assert_allclose(result.exact.scores, dist[expected], rtol=1e-5, atol=1e-6)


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

    assert min(r.approx.scores) >= r.exact.scores[0] - 1e-6
    assert r.exact.scores == sorted(r.exact.scores)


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
        assert len(r.approx.ids) == len(r.approx.scores) == 50 - r.empty_slots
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
    np.testing.assert_allclose(result.exact.scores, dist[expected], rtol=1e-5, atol=1e-6)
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


def test_stored_defaults_are_inside_the_stored_limits() -> None:
    for f in fields(STORED_LIMITS):
        bounds = getattr(STORED_LIMITS, f.name)
        assert bounds.min <= getattr(STORED_DEFAULTS, f.name) <= bounds.max, f.name
    assert STORED_DEFAULTS.ef_search >= STORED_DEFAULTS.k
    assert STORED_DEFAULTS.nprobe <= STORED_DEFAULTS.nlist
    assert STORED_LIMITS.nprobe.max <= STORED_LIMITS.nlist.max
    assert STORED_LIMITS.nlist.max * MIN_POINTS_PER_CELL <= MAX_SEARCHED


def test_stored_defaults_find_nearly_every_neighbor(data_root: Path) -> None:
    """The defaults for synthetic points miss on purpose; real data must not start that way."""
    d = STORED_DEFAULTS
    spec = stored(data_root)
    approx = hnsw(HnswParams(m=d.m, ef_construction=d.ef_construction), d.ef_search)

    found = [compare_stored(spec, c, k=d.k, approx=approx).recall for c in clicks(spec, 5)]

    assert min(found) >= 0.9


# --- stored datasets: full-dimension cosine search, t-SNE map --------------------------------

STORED_DIM = 16


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    vectors = make_dataset(
        n_base=3_000, n_queries=60, dim=STORED_DIM, n_clusters=10, spread=0.6, seed=5
    )
    write_dataset(
        root,
        "mine",
        vectors.base,
        vectors.queries,
        source=Source(kind="file", origin="unit test", public=False),
    )
    return root


def stored(root: Path, n_points: int = 2_000, dim: int = 2) -> StoredPlayground:
    return StoredPlayground(root=root, name="mine", seed=3, n_points=n_points, dim=dim)


def nearest(rows: np.ndarray[Any, Any], of: np.ndarray[Any, Any], k: int) -> list[set[int]]:
    """The k entries of each row of ``rows`` with the largest values, leaving out index ``of``."""
    rows = rows.copy()
    rows[np.arange(len(of)), of] = -np.inf
    return [set(np.argsort(-row, kind="stable")[:k].tolist()) for row in rows]


def clicks(spec: StoredPlayground, n: int = 10) -> list[tuple[float, ...]]:
    """``n`` spots on the map of ``spec``, each a little away from a dot, as a user clicks them."""
    points = stored_view(spec).points
    step = len(points) // n
    return [tuple(float(v) + 0.05 for v in points[i * step]) for i in range(n)]


def all_vectors(root: Path) -> np.ndarray[Any, Any]:
    """Every normalized vector of the dataset, by row, as the playground searches them."""
    return normalize_rows(load_dataset(root, "mine").base)


# --- the query vector built for a spot on the map --------------------------------------------


def unit(v: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return np.asarray(v / np.linalg.norm(v), dtype=np.float64)


def random_map(n: int, seed: int = 0) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """``n`` dots on a 2-D map and a normalized 8-d vector for each."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2)), normalize_rows(rng.normal(size=(n, 8)))


def by_distance(points: np.ndarray[Any, Any], at: tuple[float, ...]) -> np.ndarray[Any, Any]:
    return np.argsort(np.linalg.norm(points - np.array(at), axis=1), kind="stable")


def test_query_vector_is_a_normalized_float32_row() -> None:
    points, vectors = random_map(500)

    built = query_vector_at(points, vectors, (0.3, -0.2))

    assert built.shape == (1, 8)
    assert built.dtype == np.float32
    assert np.linalg.norm(built) == pytest.approx(1.0, abs=1e-6)


def test_query_vector_is_the_vector_its_nearest_dots_share() -> None:
    points, vectors = random_map(60)
    at = (0.1, 0.1)
    shared = unit(np.arange(1.0, 9.0))
    vectors[by_distance(points, at)[:QUERY_DOTS]] = shared

    built = query_vector_at(points, vectors, at)

    np.testing.assert_allclose(built[0], shared, atol=1e-6)


@pytest.mark.parametrize("n", [100, 10_000])
def test_query_vector_uses_the_5_nearest_dots_and_no_dot_beyond(n: int) -> None:
    points, vectors = random_map(n)
    at = (0.2, 0.4)
    order = by_distance(points, at)
    built = query_vector_at(points, vectors, at)
    far, last = vectors.copy(), vectors.copy()
    far[order[5:]] = unit(np.ones(8))
    last[order[4]] = unit(np.ones(8))

    # However many dots the map has, the 5 nearest count and the 6th and beyond do not.
    np.testing.assert_array_equal(query_vector_at(points, far, at), built)
    assert not np.allclose(query_vector_at(points, last, at), built)


def test_a_nearer_dot_weighs_more() -> None:
    # 2 dots near the spot and 3 farther away: all 5 count, and the 2 near ones still win.
    points = np.array([[0.0, 0.0]] * 2 + [[1.0, 0.0]] * 3)
    vectors = normalize_rows(np.array([[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 3))

    built = query_vector_at(points, vectors, (0.3, 0.0))[0]

    assert built[0] > built[1] > 0


def test_a_click_on_stacked_dots_gives_their_vector() -> None:
    points = np.zeros((30, 2))
    vectors = normalize_rows(np.tile([3.0, 4.0], (30, 1)))

    built = query_vector_at(points, vectors, (0.0, 0.0))

    np.testing.assert_allclose(built[0], [0.6, 0.8], atol=1e-6)


# --- the map ----------------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_stored_view_draws_every_sampled_vector(data_root: Path, dim: int) -> None:
    view = stored_view(stored(data_root, dim=dim))

    assert view.points.shape == (2_000, dim)
    assert np.isfinite(view.points).all()
    assert view.dataset_dim == STORED_DIM
    rows = view.rows.tolist()
    assert len(set(rows)) == 2_000
    assert rows == sorted(rows)
    assert rows != list(range(2_000)), "a sample, not the first rows"
    assert (view.n_searched, view.n_stored) == (3_000, 3_000)


def test_stored_map_is_the_same_for_the_same_seed(data_root: Path) -> None:
    first = stored_view(stored(data_root))
    playground._tsne_map.cache_clear()

    again = stored_view(stored(data_root))

    np.testing.assert_array_equal(first.points, again.points)


def test_a_stored_view_reports_its_map_quality_over_the_first_sampled_vectors(
    data_root: Path,
) -> None:
    view = stored_view(stored(data_root))

    drawn = all_vectors(data_root)[view.rows]
    expected = evaluate(Vectors(drawn), view.points, n_queries=QUALITY_QUERIES)

    assert view.quality == expected
    assert [q.k for q in view.quality.by_k] == [5, 10, 20, 50]
    assert 0.0 < view.quality.by_k[1].recall < 1.0


def test_stored_preservation_does_not_fit_the_map_again(data_root: Path) -> None:
    stored_view(stored(data_root))
    fits = playground._tsne_map.cache_info().misses

    first = stored_preservation(stored(data_root))

    assert first.kept.shape == (2_000, 200)
    assert stored_preservation(stored(data_root)) is first
    assert playground._tsne_map.cache_info().misses == fits


def test_true_neighbors_sit_closer_to_the_query_on_the_map_than_other_vectors(
    data_root: Path,
) -> None:
    spec = stored(data_root)
    view = stored_view(spec)

    for click in clicks(spec):
        result = compare_stored(spec, click, k=10, approx=hnsw(STRONG, 64))
        gaps = np.linalg.norm(view.points - np.array(result.query), axis=1)
        assert result.positions is not None
        found = np.array([result.positions[row] for row in result.exact.ids])
        to_found = np.linalg.norm(found - np.array(result.query), axis=1)
        assert np.median(to_found) < np.median(gaps)


def test_a_search_finds_vectors_that_the_map_does_not_draw(data_root: Path) -> None:
    spec = stored(data_root, n_points=200)
    view = stored_view(spec)
    dots = dict(zip(view.rows.tolist(), view.points.tolist(), strict=True))
    everything = all_vectors(data_root)

    result = compare_stored(spec, clicks(spec)[2], k=10, approx=ivf(32, 1))

    returned = {*result.exact.ids, *result.approx.ids}
    not_drawn = sorted(returned - dots.keys())
    assert result.n_searched == 3_000
    assert not_drawn, "with 200 of 3,000 vectors drawn, most results have no dot"
    assert result.positions is not None
    assert result.positions.keys() == returned
    for row in returned & dots.keys():
        assert list(result.positions[row]) == dots[row]
    fitted = playground._stored_map(spec).fitted
    np.testing.assert_allclose(
        [result.positions[row] for row in not_drawn],
        fitted.transform(everything[not_drawn]),
        atol=1e-3,
    )


def test_a_repeated_search_places_no_vector_twice(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = stored(data_root, n_points=210)  # a map that no other test uses
    fitted = playground._stored_map(spec).fitted
    placed: list[int] = []
    transform = type(fitted).transform

    def counted(self: FittedMap, x: NDArray[np.float32]) -> NDArray[np.float64]:
        placed.append(len(x))
        return transform(self, x)

    monkeypatch.setattr(type(fitted), "transform", counted)
    click = clicks(spec)[2]
    first, again = (
        compare_stored(spec, click, k=10, approx=hnsw(STRONG, ef)) for ef in (3_000, 2_999)
    )

    assert first.exact.ids == again.exact.ids == again.approx.ids
    assert first.positions == again.positions
    assert len(placed) == 1, "the second search found the same vectors, which have their places"


def test_the_drawn_sample_does_not_change_what_a_search_reads(data_root: Path) -> None:
    few, many = (
        compare_stored(s, (0.0, 0.0), k=10, approx=ivf(16, 16))
        for s in (stored(data_root, n_points=200), stored(data_root))
    )

    assert few.n_searched == many.n_searched == 3_000
    assert few.recall == many.recall == 1.0


def test_compare_stored_reports_the_true_neighbors_drawn_nearest_the_click(
    data_root: Path,
) -> None:
    spec = stored(data_root, n_points=3_000)
    points = stored_view(spec).points
    click = clicks(spec)[2]

    result = compare_stored(spec, click, k=10, approx=hnsw(STRONG, 64))

    nearest_dots = np.argsort(np.linalg.norm(points - np.array(click), axis=1), kind="stable")[:10]
    expected = len(set(result.exact.ids) & set(nearest_dots.tolist())) / 10
    assert result.map_recall == expected


def test_a_map_of_a_part_of_the_vectors_has_no_map_recall(data_root: Path) -> None:
    """A true neighbor without a dot says nothing about how well the map places the dots."""
    spec = stored(data_root)

    assert compare_stored(spec, clicks(spec)[2], k=10, approx=hnsw(STRONG, 64)).map_recall is None


def test_a_synthetic_search_has_no_map_recall_and_no_positions() -> None:
    result = compare(SPEC, (0.1, 0.2), k=10, approx=hnsw(STRONG, 64))

    assert result.map_recall is None
    assert result.positions is None
    assert result.n_searched == SPEC.n_points


def test_compare_stored_draws_the_query_where_it_was_clicked(data_root: Path) -> None:
    spec = stored(data_root)
    click = clicks(spec)[3]

    result = compare_stored(spec, click, k=10, approx=hnsw(STRONG, 64))

    # Equal, not close: the web app compares them to tell a current result from an old one.
    assert result.query == click


def test_stored_exact_neighbors_match_numpy_cosine_in_full_dimension(data_root: Path) -> None:
    spec = stored(data_root)
    click = clicks(spec)[4]
    base, view = all_vectors(data_root), stored_view(spec)
    query = query_vector_at(view.points, base[view.rows].astype(np.float32), click)[0]
    similarity = base.astype(np.float64) @ query
    expected = np.argsort(-similarity, kind="stable")[:10]

    result = compare_stored(spec, click, k=10, approx=hnsw(STRONG, 64))

    assert result.metric is Metric.COSINE
    assert result.exact.ids == expected.tolist()
    np.testing.assert_allclose(result.exact.scores, similarity[expected], rtol=1e-5, atol=1e-6)
    assert result.exact.scores == sorted(result.exact.scores, reverse=True)


def test_a_click_on_empty_map_space_searches_too(data_root: Path) -> None:
    spec = stored(data_root)
    points = stored_view(spec).points
    far = tuple(float(v) for v in points.max(axis=0) + 10.0)

    result = compare_stored(spec, far, k=10, approx=hnsw(STRONG, 64))

    assert result.query == far
    assert len(result.exact.ids) == 10


def test_stored_strong_settings_find_every_neighbor(data_root: Path) -> None:
    spec = stored(data_root)

    for click in clicks(spec, 5):
        assert compare_stored(spec, click, k=10, approx=ivf(16, 16)).recall == 1
        assert compare_stored(spec, click, k=10, approx=hnsw(STRONG, 200)).recall == 1


def test_stored_weak_settings_miss_neighbors(data_root: Path) -> None:
    spec = stored(data_root)

    results = [compare_stored(spec, click, k=10, approx=ivf(32, 1)) for click in clicks(spec)]

    assert any(r.missed_ids for r in results)


def test_stored_ivf_cell_centers_sit_among_their_own_points_on_the_map(data_root: Path) -> None:
    # On the map with seed 3, one of the 16 cells covers two islands far apart, so its center
    # cannot be near most of its own points. With seed 4 every cell is one island.
    spec = dataclasses.replace(stored(data_root), seed=4)
    view = stored_view(spec)

    result = compare_stored(spec, clicks(spec)[0], k=10, approx=ivf(16, 2))

    assert result.cells is not None
    centers = np.array(result.cells.centroids)
    assert centers.shape == (16, 2)
    cell_of_point = np.array(result.cells.cell_of_point)
    assert len(cell_of_point) == 2_000
    for cell, center in enumerate(centers):
        gaps = np.linalg.norm(view.points - center, axis=1)
        assert np.median(gaps[cell_of_point == cell]) < np.median(gaps), cell


def test_an_ivf_search_leaves_the_stored_map_where_the_client_drew_it(data_root: Path) -> None:
    # openTSNE's transform, which places the cell centers, moves its own map in place.
    playground._tsne_map.cache_clear()
    spec = stored(data_root)
    drawn = stored_view(spec).points.copy()  # what the client received

    result = compare_stored(spec, clicks(spec)[0], k=10, approx=ivf(16, 16))

    np.testing.assert_array_equal(stored_view(spec).points, drawn)
    # The cell centers sit among the dots the client drew, not shifted beside them. A cell split
    # over two islands has its center between them, so the test takes the median.
    assert result.cells is not None
    centers = np.array(result.cells.centroids)
    own = np.array(result.cells.cell_of_point)
    offsets = [drawn[own == c].mean(axis=0) - centers[c] for c in range(16)]
    radius = np.linalg.norm(drawn - drawn.mean(axis=0), axis=1).max()
    assert np.linalg.norm(np.median(offsets, axis=0)) < 0.02 * radius


def test_stored_sample_is_capped_at_the_dataset(data_root: Path) -> None:
    view = stored_view(stored(data_root, n_points=10_000))

    assert view.points.shape == (3_000, 2)


def test_a_cached_map_is_not_used_after_the_files_change(tmp_path: Path) -> None:
    vectors = make_dataset(n_base=200, n_queries=5, dim=8, n_clusters=3, spread=0.5, seed=0)
    source = Source(kind="file", origin="unit test", public=False)
    write_dataset(tmp_path, "edited", vectors.base, vectors.queries, source=source)
    spec = StoredPlayground(root=tmp_path, name="edited", seed=0, n_points=200)
    stored_view(spec)
    base_file = tmp_path / "edited" / "base.npy"
    later = base_file.stat().st_mtime_ns + 1_000_000_000
    np.save(base_file, vectors.base[::-1].copy())
    os.utime(base_file, ns=(later, later))

    with pytest.raises(StoredDatasetError, match="changed after the import"):
        stored_view(spec)


def few(root: Path, n: int, dim: int = 2) -> StoredPlayground:
    vectors = make_dataset(n_base=n, n_queries=3, dim=8, n_clusters=2, spread=0.5, seed=0)
    source = Source(kind="file", origin="unit test", public=False)
    write_dataset(root, "few", vectors.base, vectors.queries, source=source)
    return StoredPlayground(root=root, name="few", seed=0, n_points=100, dim=dim)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n", [4, 12, 90])
def test_a_small_dataset_is_drawn_and_searched(tmp_path: Path, n: int, dim: int) -> None:
    """Fewer vectors than t-SNE's usual number of neighbors: a first try is often this small."""
    spec = few(tmp_path, n, dim)

    view = stored_view(spec)
    result = compare_stored(spec, view.points[1].tolist(), k=3, approx=hnsw(STRONG, 20))

    assert view.points.shape == (n, dim)
    assert np.isfinite(view.points).all()
    assert len(np.unique(view.points, axis=0)) == n
    assert result.recall == 1.0


def test_a_map_of_three_vectors_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="a map needs at least 4 vectors; the dataset has 3"):
        stored_view(few(tmp_path, 3))


@pytest.mark.parametrize(
    ("query", "approx", "message"),
    [
        ((0.0, 0.0, 0.0), hnsw(STRONG, 20), "the query has 3 coordinates; the map has 2"),
        ((0.0,), hnsw(STRONG, 20), "the query has 1 coordinates; the map has 2"),
        ((0.0, 0.0), ivf(77, 1), "at least 39 points per cell; the search has 3000 points"),
    ],
    ids=["3-d-query-on-2-d-map", "1-d-query", "too-many-cells"],
)
def test_compare_stored_rejects_invalid_parameters(
    data_root: Path, query: tuple[float, ...], approx: HnswSearch | IvfSearch, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compare_stored(stored(data_root), query, k=10, approx=approx)
