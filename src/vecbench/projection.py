"""Maps of high-dimensional vectors in 2 or 3 dimensions, for the eye only.

A projection fits a map on normalized vectors (cosine, as the playground searches them) and
returns where each vector is drawn. Nothing is ever searched on the map: the search runs on the
vectors. ``projection_quality`` measures how much of each vector's neighbourhood a map keeps.

Each projection library is imported only when a map is fitted, so a benchmark run never loads
it.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import numpy as np
from numpy.typing import NDArray

from vecbench.search import Vectors

if TYPE_CHECKING:
    from openTSNE import TSNEEmbedding
    from umap import UMAP

MAP_DIMENSIONS = (2, 3)
ParamValue = int | float | str


class FittedMap(Protocol):
    @property
    def points(self) -> NDArray[np.float64]:
        """Where each fitted vector is drawn: shape (n, dim)."""

    def transform(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        """Where new vectors are drawn on the fitted map: shape (len(x), dim). They need not be
        normalized (IVF cell centers are not): cosine ignores the length."""


class Projection(Protocol):
    method: ClassVar[str]

    @property
    def threads(self) -> int:
        """Threads the fit runs on."""

    def params(self) -> dict[str, ParamValue]:
        """The settings that define the map, for result files."""

    def fit(self, x: Vectors, dim: int, seed: int) -> FittedMap:
        """Fit a ``dim``-D map of ``x``; the same ``x``, ``dim`` and ``seed`` give the same map."""


@dataclass(frozen=True)
class TsneProjection:
    """t-SNE with openTSNE: cosine distance, PCA initialization, Barnes-Hut.

    Barnes-Hut handles 3-D too (openTSNE's FFT method stops at 2-D). The learning rate is
    openTSNE's automatic one (n / 12). ``n_iter`` runs after 250 iterations of early
    exaggeration.
    """

    method: ClassVar[str] = "tsne"
    perplexity: float
    threads: int
    n_iter: int = 500

    def params(self) -> dict[str, ParamValue]:
        return {
            "perplexity": self.perplexity,
            "initialization": "pca",
            "learning_rate": "auto",
            "early_exaggeration_iter": 250,
            "n_iter": self.n_iter,
            "negative_gradient_method": "bh",
        }

    def fit(self, x: Vectors, dim: int, seed: int) -> FittedMap:
        from openTSNE import TSNE

        check_dim(dim)
        if len(x) <= 3 * self.perplexity:
            raise ValueError(
                f"a t-SNE map needs more than {3 * self.perplexity:g} vectors; "
                f"the sample has {len(x)}"
            )
        embedding = TSNE(
            n_components=dim,
            perplexity=self.perplexity,
            metric="cosine",
            initialization="pca",
            negative_gradient_method="bh",
            n_iter=self.n_iter,
            random_state=seed,
            n_jobs=self.threads,
        ).fit(x)
        return _TsneMap(embedding=embedding, points=checked_points(embedding, len(x), dim))


@dataclass(frozen=True)
class _TsneMap:
    embedding: "TSNEEmbedding"
    """openTSNE's map, which ``transform`` moves in place."""
    points: NDArray[np.float64]
    """A copy of the fitted map: it never moves."""

    def transform(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        placed = self.embedding.transform(x)
        # openTSNE 1.0.4's ``transform`` first centers ``embedding`` on its bounding box, in
        # place, and places the new points in that frame. Shift them back to where ``points``
        # are drawn: the move is one translation of every row.
        moved = np.asarray(self.embedding, dtype=np.float64)
        return np.asarray(placed, dtype=np.float64) + (self.points[:1] - moved[:1])


UMAP_EXTRA_HINT = "UMAP needs the optional umap extra: uv sync --extra umap"


@dataclass(frozen=True)
class UmapProjection:
    """UMAP (umap-learn) with cosine distance and umap-learn's other defaults.

    ``compatibility_layout=True`` keeps umap-learn 0.6's classic (0.5.x) nearest-neighbor,
    initialization and layout pipeline; 0.6 warns that a later release will switch the default
    to another optimizer, which would draw other maps. A seed makes umap-learn run on one
    thread (it overrides ``n_jobs``), so ``threads`` is 1.
    """

    method: ClassVar[str] = "umap"
    threads: ClassVar[int] = 1
    n_neighbors: int
    min_dist: float

    def params(self) -> dict[str, ParamValue]:
        return {
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
            "metric": "cosine",
            "compatibility_layout": "true",
        }

    def fit(self, x: Vectors, dim: int, seed: int) -> FittedMap:
        try:
            from umap import UMAP
        except ImportError as error:
            raise RuntimeError(UMAP_EXTRA_HINT) from error

        check_dim(dim)
        if len(x) <= self.n_neighbors:
            raise ValueError(
                f"UMAP with n_neighbors {self.n_neighbors} needs more vectors; the sample has "
                f"{len(x)}"
            )
        reducer = UMAP(
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            n_components=dim,
            metric="cosine",
            random_state=seed,
            n_jobs=1,
            compatibility_layout=True,
        )
        points = checked_points(reducer.fit_transform(x), len(x), dim)
        return _UmapMap(reducer=reducer, points=points)


@dataclass(frozen=True)
class _UmapMap:
    reducer: "UMAP"
    points: NDArray[np.float64]

    def transform(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        return np.asarray(self.reducer.transform(x), dtype=np.float64)


@dataclass(frozen=True)
class PcaProjection:
    """Principal components: the linear map that keeps the most variance, a baseline.

    The components are the eigenvectors of the covariance matrix (dim x dim), which costs one
    matrix product over the rows; an SVD of the rows also computes a factor as large as the rows.
    Each component's sign makes its largest loading positive, so a refit never mirrors the map.
    PCA has no randomness: the seed is ignored. ``threads`` is the BLAS thread count the caller
    sets; the playground does not use PCA.
    """

    method: ClassVar[str] = "pca"
    threads: int = 1

    def params(self) -> dict[str, ParamValue]:
        return {"solver": "covariance eigh"}

    def fit(self, x: Vectors, dim: int, seed: int) -> FittedMap:
        check_dim(dim)
        x64 = np.asarray(x, dtype=np.float64)
        mean = x64.mean(axis=0)
        centered = x64 - mean
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
        components = eigenvectors[:, np.argsort(eigenvalues)[::-1][:dim]].T
        if len(components) < dim:
            raise ValueError(f"a {dim}-D PCA map needs vectors of at least {dim} dimensions")
        largest = components[np.arange(dim), np.abs(components).argmax(axis=1)]
        components = components * np.where(largest < 0, -1.0, 1.0)[:, None]
        points = checked_points(centered @ components.T, len(x), dim)
        return _LinearMap(mean=mean, components=components, points=points)


@dataclass(frozen=True)
class _LinearMap:
    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    """One row per map axis."""
    points: NDArray[np.float64]

    def transform(self, x: NDArray[np.float32]) -> NDArray[np.float64]:
        centered = np.asarray(x, dtype=np.float64) - self.mean
        result: NDArray[np.float64] = centered @ self.components.T
        return result


def checked_points(points: Any, n: int, dim: int) -> NDArray[np.float64]:
    """A fitted map's points as float64, after checking their shape and that they are finite."""
    array = np.array(points, dtype=np.float64)
    if array.shape != (n, dim):
        raise ValueError(f"the map has shape {array.shape}, expected {(n, dim)}")
    if not np.isfinite(array).all():
        raise ValueError("the map has coordinates that are not finite")
    return array


def check_dim(dim: int) -> None:
    if dim not in MAP_DIMENSIONS:
        raise ValueError(f"a map has 2 or 3 dimensions, got {dim}")
