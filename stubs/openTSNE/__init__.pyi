"""Types for the part of openTSNE that vecbench uses. openTSNE ships no ``py.typed``, so strict
mypy refuses every call to it.

Only what the code calls is declared, so mypy still checks every use; the tests run the real
library, so a wrong declaration fails there.
"""

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

class TSNEEmbedding(np.ndarray[Any, np.dtype[np.float64]]):
    """A fitted map: one row of map coordinates per fitted vector."""

    def transform(self, X: ArrayLike) -> np.ndarray[Any, np.dtype[np.float64]]: ...

class TSNE:
    def __init__(
        self,
        n_components: int = ...,
        perplexity: float = ...,
        initialization: Literal["pca", "random", "spectral"] = ...,
        metric: str = ...,
        n_jobs: int = ...,
        negative_gradient_method: Literal["fft", "bh", "auto"] = ...,
        n_iter: int = ...,
        random_state: int | None = ...,
    ) -> None: ...
    def fit(self, X: ArrayLike) -> TSNEEmbedding: ...
