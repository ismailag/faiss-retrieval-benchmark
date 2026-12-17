"""Types for the part of h5py that vecbench uses. h5py ships no type information.

Only what the code calls is declared, so mypy still checks every use; the tests run the real
library, so a wrong declaration fails there.
"""

from collections.abc import MutableMapping
from os import PathLike
from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

class Dataset:
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    def __getitem__(self, key: slice) -> NDArray[Any]: ...

class File:
    attrs: MutableMapping[str, Any]
    def __init__(self, name: str | PathLike[str], mode: str) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
    def __contains__(self, name: str) -> bool: ...
    def __getitem__(self, name: str) -> Dataset: ...
    def __setitem__(self, name: str, value: ArrayLike) -> None: ...
