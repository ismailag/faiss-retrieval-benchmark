import sys
from typing import Any

import numpy as np
import pytest

from vecbench.datasets import make_dataset
from vecbench.projection import (
    PcaProjection,
    Projection,
    TsneProjection,
    UmapProjection,
    checked_points,
)
from vecbench.search import Metric, Vectors, prepare

TSNE = TsneProjection(perplexity=10, threads=1)
PCA = PcaProjection()
UMAP = UmapProjection(n_neighbors=10, min_dist=0.1)
PROJECTIONS = [TSNE, PCA, UMAP]


def clustered(n: int = 400, dim: int = 12, seed: int = 2) -> Vectors:
    data = make_dataset(n_base=n, n_queries=0, dim=dim, n_clusters=5, spread=0.4, seed=seed)
    return prepare(data.base, Metric.COSINE)


@pytest.mark.parametrize("projection", PROJECTIONS, ids=lambda p: p.method)
@pytest.mark.parametrize("dim", [2, 3])
def test_a_projection_draws_every_vector_the_same_way_for_one_seed(
    projection: Projection, dim: int
) -> None:
    x = clustered()

    first, again = projection.fit(x, dim, seed=5), projection.fit(x, dim, seed=5)

    assert first.points.shape == (400, dim)
    assert np.isfinite(first.points).all()
    np.testing.assert_array_equal(first.points, again.points)


@pytest.mark.parametrize("projection", [TSNE, PCA], ids=lambda p: p.method)
def test_transform_places_fitted_vectors_on_their_own_dots(projection: Projection) -> None:
    x = clustered()
    fitted = projection.fit(x, 2, seed=5)
    drawn = fitted.points.copy()

    placed = fitted.transform(x[:50])
    placed_again = fitted.transform(x[:50])

    radius = np.linalg.norm(drawn - drawn.mean(axis=0), axis=1).max()
    assert np.median(np.linalg.norm(placed - drawn[:50], axis=1)) < 0.02 * radius
    np.testing.assert_allclose(placed_again, placed, atol=1e-6 * radius)
    np.testing.assert_array_equal(fitted.points, drawn)


@pytest.mark.parametrize("projection", PROJECTIONS, ids=lambda p: p.method)
def test_a_map_has_two_or_three_dimensions(projection: Projection) -> None:
    with pytest.raises(ValueError, match="2 or 3 dimensions, got 4"):
        projection.fit(clustered(), 4, seed=5)


def test_tsne_params_record_its_settings() -> None:
    params = TsneProjection(perplexity=15, threads=4, n_iter=750).params()

    assert params["perplexity"] == 15
    assert params["n_iter"] == 750
    assert params["early_exaggeration_iter"] == 250
    assert params["initialization"] == "pca"


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (np.zeros((10, 3)), "shape"),
        (np.zeros((9, 2)), "shape"),
        (np.full((10, 2), np.inf), "finite"),
    ],
)
def test_checked_points_rejects_a_bad_map(points: np.ndarray[Any, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        checked_points(points, 10, 2)


@pytest.mark.parametrize("dim", [2, 3])
def test_pca_draws_the_top_principal_components(dim: int) -> None:
    x = clustered()
    x64 = np.asarray(x, dtype=np.float64)
    centered = x64 - x64.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    expected = centered @ vt[:dim].T

    points = PCA.fit(x, dim, seed=0).points

    # Each axis equals an SVD component up to its sign.
    for axis in range(dim):
        signed = np.sign(points[:, axis] @ expected[:, axis])
        np.testing.assert_allclose(points[:, axis], signed * expected[:, axis], atol=1e-9)


def test_pca_transform_is_the_same_linear_map() -> None:
    x = clustered()
    fitted = PCA.fit(x, 2, seed=0)

    np.testing.assert_allclose(fitted.transform(x), fitted.points, atol=1e-12)


def test_pca_needs_as_many_vector_dimensions_as_map_axes() -> None:
    with pytest.raises(ValueError, match="at least 3 dimensions"):
        PCA.fit(prepare(np.random.default_rng(0).normal(size=(20, 2)), Metric.COSINE), 3, seed=0)


def test_umap_params_record_its_settings() -> None:
    assert UmapProjection(n_neighbors=30, min_dist=0.0).params() == {
        "n_neighbors": 30,
        "min_dist": 0.0,
        "metric": "cosine",
        "compatibility_layout": "true",
    }


def test_umap_without_its_extra_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "umap", None)  # makes `import umap` raise ImportError

    with pytest.raises(RuntimeError, match="uv sync --extra umap"):
        UMAP.fit(clustered(), 2, seed=5)


def test_umap_transform_places_fitted_vectors_near_their_own_dots_without_a_shift() -> None:
    # UMAP's transform optimizes each new point again (umap-learn's transform_seed), so a fitted
    # vector lands near its dot, not on it (2.4% of the radius here). What must not happen is a
    # shift of every placed point, as openTSNE's in-place recentering caused.
    x = clustered()
    fitted = UMAP.fit(x, 2, seed=5)
    drawn = fitted.points.copy()

    offsets = fitted.transform(x[:50]) - drawn[:50]

    radius = np.linalg.norm(drawn - drawn.mean(axis=0), axis=1).max()
    assert np.median(np.linalg.norm(offsets, axis=1)) < 0.05 * radius
    assert np.linalg.norm(np.median(offsets, axis=0)) < 0.02 * radius
    np.testing.assert_array_equal(fitted.points, drawn)
