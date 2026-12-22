"""File helpers: streaming reads, and writes that readers never see half done."""

import hashlib
import os
from collections.abc import Callable, Iterable
from pathlib import Path

CHUNK_BYTES = 1 << 20
"""Read size for streaming a large file through a hash or a download."""


def sha256_of(paths: Iterable[Path]) -> tuple[int, str]:
    """Total size and SHA-256 of the bytes of ``paths``, read in order as one stream."""
    digest = hashlib.sha256()
    size = 0
    for path in paths:
        with path.open("rb") as f:
            while chunk := f.read(CHUNK_BYTES):
                size += len(chunk)
                digest.update(chunk)
    return size, digest.hexdigest()


def write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """Call ``write`` with a temporary path beside ``path``, then move the file onto ``path``.

    ``path`` then holds the complete new content, or its old content if ``write`` failed.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
