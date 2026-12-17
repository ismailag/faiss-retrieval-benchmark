import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from vecbench.store import Source, load_dataset, write_dataset

SOURCE = Source(kind="test", origin="unit test", public=False)


def _vectors(n: int, dim: int = 4, seed: int = 0) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def _sha256_of(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def test_write_then_load_round_trip(tmp_path: Path) -> None:
    base, queries = _vectors(50), _vectors(5, seed=1)

    written = write_dataset(tmp_path, "tiny", base, queries, source=SOURCE)
    loaded = load_dataset(tmp_path, "tiny")

    assert np.array_equal(loaded.base, base)
    assert np.array_equal(loaded.queries, queries)
    assert loaded.base.dtype == np.float32
    assert loaded.base.flags.c_contiguous
    assert loaded.manifest == written
    assert (written.n_base, written.n_queries, written.dim) == (50, 5, 4)
    assert written.source == SOURCE
    folder = tmp_path / "tiny"
    assert written.sha256 == _sha256_of(folder / "base.npy", folder / "queries.npy")


def test_write_converts_to_float32(tmp_path: Path) -> None:
    base = _vectors(10).astype(np.float64)

    write_dataset(tmp_path, "f64", base, _vectors(2), source=SOURCE)

    assert load_dataset(tmp_path, "f64").base.dtype == np.float32


def test_write_drops_zero_rows_and_counts_them(tmp_path: Path) -> None:
    base, queries = _vectors(10), _vectors(4, seed=1)
    base[[2, 7]] = 0.0
    queries[1] = 0.0

    manifest = write_dataset(tmp_path, "zeros", base, queries, source=SOURCE)
    loaded = load_dataset(tmp_path, "zeros")

    assert (manifest.dropped_zero_base, manifest.dropped_zero_queries) == (2, 1)
    assert np.array_equal(loaded.base, np.delete(base, [2, 7], axis=0))
    assert np.array_equal(loaded.queries, np.delete(queries, [1], axis=0))
    assert (manifest.n_base, manifest.n_queries) == (8, 3)


def test_write_counts_duplicate_base_rows(tmp_path: Path) -> None:
    base = _vectors(10)
    base[5] = base[0]
    base[6] = base[0]
    base[9] = base[3]

    manifest = write_dataset(tmp_path, "dups", base, _vectors(2, seed=1), source=SOURCE)

    assert manifest.duplicate_base_rows == 3


@pytest.mark.parametrize(
    ("base", "queries", "message"),
    [
        (np.full((4, 3), np.nan, dtype=np.float32), _vectors(2, 3), "base must be finite"),
        (_vectors(4, 3), np.full((2, 3), np.inf, dtype=np.float32), "queries must be finite"),
        (np.ones(4, dtype=np.float32), _vectors(2, 3), "base must be a 2-D array"),
        (np.ones((4, 3), dtype=np.int64), _vectors(2, 3), "base must have a float dtype"),
        (_vectors(4, 3), _vectors(2, 5), "dimension"),
        (np.zeros((4, 3), dtype=np.float32), _vectors(2, 3), "base has no non-zero vectors"),
        (_vectors(4, 3), np.zeros((0, 3), dtype=np.float32), "queries has no non-zero vectors"),
        # Finite in float64, infinite after the conversion to float32.
        (np.full((4, 3), 1e300), _vectors(2, 3), "base must be finite"),
    ],
)
def test_write_rejects_invalid_vectors(
    tmp_path: Path, base: np.ndarray[Any, Any], queries: np.ndarray[Any, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        write_dataset(tmp_path, "bad", base, queries, source=SOURCE)

    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("name", ["", "../escape", "a/b", "Upper", "-lead", "x" * 65, "dot.name"])
def test_invalid_names_are_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="dataset name"):
        write_dataset(tmp_path, name, _vectors(4), _vectors(2), source=SOURCE)
    with pytest.raises(ValueError, match="dataset name"):
        load_dataset(tmp_path, name)


def test_write_refuses_an_existing_dataset(tmp_path: Path) -> None:
    write_dataset(tmp_path, "once", _vectors(4), _vectors(2), source=SOURCE)

    with pytest.raises(FileExistsError, match="once"):
        write_dataset(tmp_path, "once", _vectors(4, seed=3), _vectors(2), source=SOURCE)

    assert np.array_equal(load_dataset(tmp_path, "once").base, _vectors(4))


def test_write_dataset_leaves_no_partial_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_save = np.save
    calls = 0

    def fail_on_second_save(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        real_save(*args, **kwargs)

    monkeypatch.setattr(np, "save", fail_on_second_save)

    with pytest.raises(OSError, match="disk full"):
        write_dataset(tmp_path, "partial", _vectors(4), _vectors(2), source=SOURCE)

    assert list(tmp_path.iterdir()) == []


def test_load_missing_dataset_names_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent"):
        load_dataset(tmp_path, "absent")


def test_load_detects_files_changed_after_import(tmp_path: Path) -> None:
    write_dataset(tmp_path, "edited", _vectors(4), _vectors(2), source=SOURCE)
    np.save(tmp_path / "edited" / "base.npy", _vectors(4, seed=9))

    with pytest.raises(ValueError, match="changed after the import"):
        load_dataset(tmp_path, "edited")


def test_load_checks_the_expected_sha256(tmp_path: Path) -> None:
    manifest = write_dataset(tmp_path, "pinned", _vectors(4), _vectors(2), source=SOURCE)

    assert load_dataset(tmp_path, "pinned", expect_sha256=manifest.sha256).manifest == manifest
    with pytest.raises(ValueError, match=r"expected 0{64}$"):
        load_dataset(tmp_path, "pinned", expect_sha256="0" * 64)


def test_load_refuses_pickled_npy(tmp_path: Path) -> None:
    write_dataset(tmp_path, "pickled", _vectors(4), _vectors(2), source=SOURCE)
    folder = tmp_path / "pickled"
    objects = np.empty(4, dtype=object)
    np.save(folder / "base.npy", objects, allow_pickle=True)
    # Give the manifest the new hash, so the load reaches the array file itself.
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["sha256"] = _sha256_of(folder / "base.npy", folder / "queries.npy")
    (folder / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="allow_pickle"):
        load_dataset(tmp_path, "pickled")


def test_load_refuses_arrays_that_disagree_with_the_manifest(tmp_path: Path) -> None:
    write_dataset(tmp_path, "shape", _vectors(4), _vectors(2), source=SOURCE)
    folder = tmp_path / "shape"
    np.save(folder / "base.npy", _vectors(6))
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["sha256"] = _sha256_of(folder / "base.npy", folder / "queries.npy")
    (folder / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=r"shape \(6, 4\)"):
        load_dataset(tmp_path, "shape")


def test_a_held_out_split_records_its_seed(tmp_path: Path) -> None:
    manifest = write_dataset(
        tmp_path,
        "held",
        _vectors(8),
        _vectors(2, seed=1),
        source=SOURCE,
        query_split="held_out",
        split_seed=11,
    )

    assert (manifest.query_split, manifest.split_seed) == ("held_out", 11)
    assert load_dataset(tmp_path, "held").manifest == manifest


@pytest.mark.parametrize(
    ("split", "seed"), [("held_out", None), ("source", 3)], ids=["held-out-no-seed", "source-seed"]
)
def test_the_split_seed_is_set_exactly_for_a_held_out_split(
    tmp_path: Path, split: Literal["source", "held_out"], seed: int | None
) -> None:
    with pytest.raises(ValueError, match="split_seed"):
        write_dataset(
            tmp_path,
            "bad",
            _vectors(8),
            _vectors(2),
            source=SOURCE,
            query_split=split,
            split_seed=seed,
        )

    assert not (tmp_path / "bad").exists()
