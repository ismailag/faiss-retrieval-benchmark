from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from vecbench.sources import (
    ANN_BENCHMARKS,
    AnnBenchmarksFile,
    import_ann_benchmarks,
    read_ann_benchmarks,
)
from vecbench.store import load_dataset

AnnFileWriter = Callable[..., AnnBenchmarksFile]
"""The ``ann_file`` fixture (tests/conftest.py)."""


def test_glove_100_is_pinned_by_size_and_hash() -> None:
    glove = ANN_BENCHMARKS["glove-100-angular"]

    assert glove.url == "http://ann-benchmarks.com/glove-100-angular.hdf5"
    assert glove.size_bytes == 485_413_888
    assert glove.sha256 == "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"


def test_read_ann_benchmarks_hdf5(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    path = tmp_path / "tiny.hdf5"
    ann_file(path)

    data = read_ann_benchmarks(path)

    assert data.train.shape == (80, 8)
    assert data.test.shape == (6, 8)
    assert data.neighbors.shape == (6, 20)
    assert data.train.dtype == np.float32


def test_reader_rejects_a_non_angular_file(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    path = tmp_path / "l2.hdf5"
    ann_file(path, distance="euclidean")

    with pytest.raises(ValueError, match="angular"):
        read_ann_benchmarks(path)


def test_reader_rejects_a_file_without_queries(tmp_path: Path) -> None:
    path = tmp_path / "partial.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = "angular"
        f["train"] = np.ones((4, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="test"):
        read_ann_benchmarks(path)


def test_import_from_a_local_file(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5")
    root = tmp_path / "data"

    manifest = import_ann_benchmarks(
        spec, root=root, downloads=tmp_path / "downloads", file=tmp_path / "tiny.hdf5"
    )

    stored = load_dataset(root, "tiny-angular")
    assert (manifest.n_base, manifest.n_queries, manifest.dim) == (80, 6, 8)
    assert manifest.query_split == "source"
    assert manifest.ground_truth_agreement == 1.0
    source = manifest.source
    assert (source.kind, source.origin, source.public) == ("ann-benchmarks", "tiny-angular", True)
    assert (source.url, source.license) == (spec.url, "PDDL-1.0")
    assert np.array_equal(stored.base, read_ann_benchmarks(tmp_path / "tiny.hdf5").train)
    assert not (tmp_path / "downloads").exists()


def test_import_downloads_once_and_reuses_the_download(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    published = tmp_path / "published.hdf5"
    spec = ann_file(published)
    downloads = tmp_path / "downloads"

    import_ann_benchmarks(spec, root=tmp_path / "a", downloads=downloads)
    published.unlink()  # a second download would now fail
    import_ann_benchmarks(spec, root=tmp_path / "b", downloads=downloads)

    assert [p.name for p in downloads.iterdir()] == ["tiny-angular.hdf5"]
    assert load_dataset(tmp_path / "b", "tiny-angular").manifest.n_base == 80


def test_import_rejects_a_download_with_another_hash(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "published.hdf5")
    wrong = AnnBenchmarksFile(**{**vars(spec), "sha256": "0" * 64})
    downloads = tmp_path / "downloads"

    with pytest.raises(ValueError, match=f"SHA-256 {spec.sha256}; expected .* and 0{{64}}"):
        import_ann_benchmarks(wrong, root=tmp_path / "data", downloads=downloads)

    assert list(downloads.iterdir()) == []
    assert not (tmp_path / "data").exists()


def test_import_stops_a_download_larger_than_expected(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "published.hdf5")
    smaller = AnnBenchmarksFile(**{**vars(spec), "size_bytes": spec.size_bytes - 1})
    downloads = tmp_path / "downloads"

    with pytest.raises(ValueError, match="more than the expected"):
        import_ann_benchmarks(smaller, root=tmp_path / "data", downloads=downloads)

    assert list(downloads.iterdir()) == []


def test_import_rejects_a_local_file_with_another_hash(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5")
    other = tmp_path / "other.hdf5"
    ann_file(other, distance="dot")

    with pytest.raises(ValueError, match="SHA-256"):
        import_ann_benchmarks(spec, root=tmp_path / "data", downloads=tmp_path, file=other)

    assert not (tmp_path / "data").exists()


def test_import_rejects_published_neighbors_that_disagree(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "tiny.hdf5", wrong_neighbors=True)

    with pytest.raises(ValueError, match=r"agree on 0\.000"):
        import_ann_benchmarks(
            spec, root=tmp_path / "data", downloads=tmp_path, file=tmp_path / "tiny.hdf5"
        )

    assert not (tmp_path / "data").exists()
