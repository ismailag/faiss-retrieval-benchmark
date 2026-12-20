"""Types for the part of umap-learn that vecbench uses. umap-learn ships ``py.typed`` but leaves
these functions unannotated, so strict mypy refuses every call to them.

Only what the code calls is declared, so mypy still checks every use; the tests run the real
library, so a wrong declaration fails there.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

class UMAP:
    def __init__(
        self,
        n_neighbors: float = ...,
        n_components: int = ...,
        min_dist: float = ...,
        metric: str = ...,
        n_jobs: int = ...,
        random_state: int | None = ...,
        compatibility_layout: bool | None = ...,
    ) -> None: ...
    def fit_transform(self, X: ArrayLike) -> NDArray[np.float32]: ...
    def transform(self, X: ArrayLike) -> NDArray[np.float32]: ...
