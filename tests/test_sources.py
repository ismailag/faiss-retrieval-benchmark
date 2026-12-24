import hashlib
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

from vecbench.sources import (
    ANN_BENCHMARKS,
    AnnBenchmarksFile,
    PinnedFile,
    SourceError,
    fetch_pinned,
    held_out_split,
    import_ann_benchmarks,
    import_file,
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


def test_a_download_says_how_much_is_here(tmp_path: Path) -> None:
    published = tmp_path / "model.bin"
    published.write_bytes(bytes(25 << 20))
    sha256 = hashlib.sha256(published.read_bytes()).hexdigest()
    spec = PinnedFile(url=published.as_uri(), size_bytes=25 << 20, sha256=sha256)
    messages: list[str] = []

    fetch_pinned(spec, tmp_path / "copy.bin", messages.append)

    assert messages[1:3] == ["downloaded 10 of 26 MB", "downloaded 21 of 26 MB"]


def test_import_rejects_a_download_with_another_hash(
    tmp_path: Path, ann_file: AnnFileWriter
) -> None:
    spec = ann_file(tmp_path / "published.hdf5")
    wrong = AnnBenchmarksFile(**{**vars(spec), "sha256": "0" * 64})
    downloads = tmp_path / "downloads"

    with pytest.raises(SourceError, match=f"SHA-256 {spec.sha256}; expected .* and 0{{64}}"):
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


# --- local files and held-out queries --------------------------------------------------------


def _rows(n: int, dim: int = 4) -> np.ndarray:
    return np.random.default_rng(3).standard_normal((n, dim)).astype(np.float32)


def test_held_out_split_is_disjoint_seeded_and_keeps_the_base_order() -> None:
    vectors = _rows(50)

    base, queries = held_out_split(vectors, 10, seed=1)
    again_base, again_queries = held_out_split(vectors, 10, seed=1)
    other_base, _ = held_out_split(vectors, 10, seed=2)

    assert (base.shape, queries.shape) == ((40, 4), (10, 4))
    rows = [row.tobytes() for row in vectors]
    base_rows, query_rows = [r.tobytes() for r in base], [r.tobytes() for r in queries]
    assert set(base_rows).isdisjoint(query_rows)
    assert sorted(base_rows + query_rows) == sorted(rows)
    assert base_rows == [r for r in rows if r in set(base_rows)]  # original order
    assert np.array_equal(base, again_base)
    assert np.array_equal(queries, again_queries)
    assert not np.array_equal(base, other_base)


@pytest.mark.parametrize("n_queries", [0, 50, 51])
def test_held_out_split_needs_rows_on_both_sides(n_queries: int) -> None:
    with pytest.raises(ValueError, match="n_queries must be between 1 and 49"):
        held_out_split(_rows(50), n_queries, seed=0)


def test_held_out_split_needs_a_matrix() -> None:
    with pytest.raises(ValueError, match="2-D"):
        held_out_split(np.ones(50, dtype=np.float32), 5, seed=0)


def test_import_a_npy_file_holds_out_queries(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npy"
    np.save(path, _rows(60))

    manifest = import_file(path, root=tmp_path / "data", name="mine", n_queries=12, seed=5)

    assert (manifest.n_base, manifest.n_queries, manifest.dim) == (48, 12, 4)
    assert (manifest.query_split, manifest.split_seed) == ("held_out", 5)
    assert (manifest.source.kind, manifest.source.public) == ("file", False)
    assert manifest.ground_truth_agreement is None
    expected_base, expected_queries = held_out_split(_rows(60), 12, seed=5)
    stored = load_dataset(tmp_path / "data", "mine")
    assert np.array_equal(stored.base, expected_base)
    assert np.array_equal(stored.queries, expected_queries)


def test_import_an_hdf5_file_uses_its_own_split(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    manifest = import_file(tmp_path / "tiny.hdf5", root=tmp_path / "data", name="tiny")

    assert (manifest.n_base, manifest.n_queries) == (80, 6)
    assert (manifest.query_split, manifest.split_seed) == ("source", None)
    assert manifest.ground_truth_agreement == 1.0


@pytest.mark.parametrize(("n_queries", "seed"), [(3, None), (None, 0)])
def test_import_file_rejects_held_out_options_for_an_hdf5_file(
    tmp_path: Path, ann_file: AnnFileWriter, n_queries: int | None, seed: int | None
) -> None:
    ann_file(tmp_path / "tiny.hdf5")

    with pytest.raises(ValueError, match="has its own queries"):
        import_file(
            tmp_path / "tiny.hdf5",
            root=tmp_path / "data",
            name="tiny",
            n_queries=n_queries,
            seed=seed,
        )

    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    ("rows", "n_queries"),
    [(6_000, 1_000), (5_000, 1_000), (1_050, 210), (12, 2), (3, 1)],
)
def test_import_a_npy_file_holds_out_the_default_sample(
    tmp_path: Path, rows: int, n_queries: int
) -> None:
    path = tmp_path / "vectors.npy"
    np.save(path, _rows(rows))

    manifest = import_file(path, root=tmp_path / "data", name="mine")

    # 1,000, but at most a fifth: a small source must keep most of its vectors as the base.
    assert (manifest.n_base, manifest.n_queries) == (rows - n_queries, n_queries)
    assert manifest.split_seed == 0


def test_import_file_reports_progress(tmp_path: Path, ann_file: AnnFileWriter) -> None:
    ann_file(tmp_path / "tiny.hdf5")
    messages: list[str] = []

    import_file(
        tmp_path / "tiny.hdf5", root=tmp_path / "data", name="tiny", progress=messages.append
    )

    assert any("comparing FAISS exact search" in m for m in messages)
    assert any("writing the stored dataset 'tiny'" in m for m in messages)


def test_import_file_refuses_a_pickled_npy(tmp_path: Path) -> None:
    path = tmp_path / "objects.npy"
    np.save(path, np.empty(10, dtype=object), allow_pickle=True)

    with pytest.raises(ValueError, match="allow_pickle"):
        import_file(path, root=tmp_path / "data", name="x", n_queries=2, seed=0)

    assert not (tmp_path / "data").exists()


def test_import_file_rejects_other_file_types(tmp_path: Path) -> None:
    path = tmp_path / "vectors.csv"
    path.write_text("1,2\n")

    with pytest.raises(ValueError, match=r"unsupported file type '\.csv'"):
        import_file(path, root=tmp_path / "data", name="x", n_queries=1, seed=0)
