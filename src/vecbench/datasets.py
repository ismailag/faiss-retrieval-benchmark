"""Seeded synthetic vectors drawn from a Gaussian mixture (clustered data)."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SyntheticVectors:
    base: NDArray[np.float32]
    """Database vectors, shape (n_base, dim), C-contiguous."""
    queries: NDArray[np.float32]
    """Query vectors from the same mixture, shape (n_queries, dim). Not copies of base rows."""
    base_clusters: NDArray[np.int64]
    """Cluster index of each base vector, shape (n_base,)."""


def make_dataset(
    *,
    n_base: int,
    n_queries: int,
    dim: int,
    n_clusters: int,
    spread: float,
    seed: int,
) -> SyntheticVectors:
    """Draw base and query vectors from a seeded mixture of isotropic Gaussians.

    Cluster centers have an expected norm of about 1. Each point is its center plus Gaussian
    noise whose expected norm is about ``spread``, so ``spread`` controls how much clusters
    overlap independently of ``dim``. Centers, labels and noise of base points and queries all
    use separate random streams, so the base set does not change when only ``n_queries``
    changes, and a smaller set is a prefix of a larger one.
    """
    if n_base < 1:
        raise ValueError(f"n_base must be >= 1, got {n_base}")
    if n_queries < 0:
        raise ValueError(f"n_queries must be >= 0, got {n_queries}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    if not (math.isfinite(spread) and spread > 0):
        raise ValueError(f"spread must be finite and > 0, got {spread}")

    centers_rng, *point_rngs = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    )
    scale = 1.0 / math.sqrt(dim)
    centers = centers_rng.standard_normal((n_clusters, dim)) * scale

    def sample(
        label_rng: np.random.Generator, noise_rng: np.random.Generator, n: int
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        labels = label_rng.integers(0, n_clusters, size=n, dtype=np.int64)
        noise = noise_rng.standard_normal((n, dim)) * (spread * scale)
        points = np.ascontiguousarray(centers[labels] + noise, dtype=np.float32)
        return points, labels

    base, base_clusters = sample(point_rngs[0], point_rngs[1], n_base)
    queries, _ = sample(point_rngs[2], point_rngs[3], n_queries)
    return SyntheticVectors(base=base, queries=queries, base_clusters=base_clusters)
