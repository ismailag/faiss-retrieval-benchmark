from typing import Any

import numpy as np
import pytest

from vecbench.datasets import make_dataset
from vecbench.projection import PcaProjection, Projection, TsneProjection, checked_points
from vecbench.search import Metric, Vectors, prepare

TSNE = TsneProjection(perplexity=10, threads=1)
PCA = PcaProjection()
PROJECTIONS = [TSNE, PCA]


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


@pytest.mark.parametrize("projection", PROJECTIONS, ids=lambda p: p.method)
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
