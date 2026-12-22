"""Types for the part of umap-learn that vecbench uses. umap-learn ships ``py.typed`` but leaves
these calls untyped, so strict mypy refuses them.

Only what the code calls is declared, so mypy still checks every use; the tests run the real
library, so a wrong declaration fails there.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

class UMAP:
    def __init__(
        self,
        n_neighbors: int = ...,
        n_components: int = ...,
        metric: str = ...,
        min_dist: float = ...,
        n_jobs: int = ...,
        random_state: int | None = ...,
        compatibility_layout: bool | None = ...,
    ) -> None: ...
    def fit_transform(self, X: ArrayLike) -> np.ndarray[Any, np.dtype[np.float32]]: ...
    def transform(self, X: ArrayLike) -> np.ndarray[Any, np.dtype[np.float32]]: ...
