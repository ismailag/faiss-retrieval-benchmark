import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from vecbench import store
from vecbench.store import (
    Passage,
    Source,
    SourceText,
    StoredDatasetError,
    load_dataset,
    read_passages,
    remove_dataset,
    sample_dataset,
    write_dataset,
)

SOURCE = Source(kind="file", origin="unit test", public=False)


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


def test_sample_reads_seeded_rows_of_the_stored_arrays(tmp_path: Path) -> None:
    base, queries = _vectors(500), _vectors(40, seed=1)
    write_dataset(tmp_path, "big", base, queries, source=SOURCE)

    sample = sample_dataset(tmp_path, "big", n_base=50, n_queries=10, seed=3)

    assert sample.base.shape == (50, 4)
    assert sample.queries.shape == (10, 4)
    assert sample.base.dtype == np.float32
    assert sample.base.flags.c_contiguous
    assert len(set(sample.base_ids.tolist())) == 50
    assert np.array_equal(sample.base, base[sample.base_ids])
    assert np.array_equal(sample.queries, queries[sample.query_ids])
    assert sample.manifest == load_dataset(tmp_path, "big").manifest


def test_sample_is_deterministic_per_seed(tmp_path: Path) -> None:
    write_dataset(tmp_path, "seeded", _vectors(500), _vectors(40, seed=1), source=SOURCE)

    first = sample_dataset(tmp_path, "seeded", n_base=50, n_queries=10, seed=3)
    again = sample_dataset(tmp_path, "seeded", n_base=50, n_queries=10, seed=3)
    other = sample_dataset(tmp_path, "seeded", n_base=50, n_queries=10, seed=4)

    assert np.array_equal(first.base_ids, again.base_ids)
    assert np.array_equal(first.query_ids, again.query_ids)
    assert not np.array_equal(first.base_ids, other.base_ids)


def test_sample_is_capped_at_the_stored_rows(tmp_path: Path) -> None:
    base, queries = _vectors(30), _vectors(5, seed=1)
    write_dataset(tmp_path, "small", base, queries, source=SOURCE)

    sample = sample_dataset(tmp_path, "small", n_base=1_000, n_queries=1_000, seed=0)

    assert sorted(sample.base_ids.tolist()) == list(range(30))
    assert sorted(sample.query_ids.tolist()) == list(range(5))


def test_sample_detects_files_changed_after_import(tmp_path: Path) -> None:
    write_dataset(tmp_path, "edited", _vectors(40), _vectors(4), source=SOURCE)
    sample_dataset(tmp_path, "edited", n_base=10, n_queries=2, seed=0)
    base_file = tmp_path / "edited" / "base.npy"
    before = base_file.stat().st_mtime_ns
    np.save(base_file, _vectors(40, seed=9))
    # The digest cache keys on the file's modification time, which this file system stores in
    # steps of a few milliseconds: give the rewrite the later time a real edit would have.
    os.utime(base_file, ns=(before + 1_000_000_000, before + 1_000_000_000))

    with pytest.raises(ValueError, match="changed after the import"):
        sample_dataset(tmp_path, "edited", n_base=10, n_queries=2, seed=0)


def test_sample_hashes_unchanged_files_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_dataset(tmp_path, "cached", _vectors(40), _vectors(4), source=SOURCE)
    calls: list[Path] = []
    real = store._digest

    def counting(folder: Path) -> str:
        calls.append(folder)
        return real(folder)

    monkeypatch.setattr(store, "_digest", counting)

    for seed in range(3):
        sample_dataset(tmp_path, "cached", n_base=10, n_queries=2, seed=seed)

    assert len(calls) == 1


@pytest.mark.parametrize(
    ("stored", "message"),
    [
        (_vectors(60).astype(np.float64), "holds float64"),
        (np.asfortranarray(_vectors(40)), "C-ordered"),
        (_vectors(60), r"shape \(60, 4\)"),
    ],
    ids=["float64", "fortran-order", "other-shape"],
)
def test_sample_refuses_arrays_that_disagree_with_the_manifest(
    tmp_path: Path, stored: np.ndarray[Any, Any], message: str
) -> None:
    write_dataset(tmp_path, "shape", _vectors(40), _vectors(4), source=SOURCE)
    folder = tmp_path / "shape"
    np.save(folder / "base.npy", stored)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["sha256"] = _sha256_of(folder / "base.npy", folder / "queries.npy")
    (folder / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=message):
        sample_dataset(tmp_path, "shape", n_base=10, n_queries=2, seed=0)


def test_sample_missing_dataset_names_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent"):
        sample_dataset(tmp_path, "absent", n_base=10, n_queries=2, seed=0)


# --- source text -----------------------------------------------------------------------------


def _text(n_base: int, n_queries: int) -> SourceText:
    """Text with line breaks, quotes and non-Latin letters; base row 1 has none."""
    return SourceText(
        field="body",
        base=[
            Passage(i, None if i == 1 else f'base "{i}"\nzweite Zeile ü {i}') for i in range(n_base)
        ],
        queries=[Passage(f"q-{i}", f"query {i} 向量") for i in range(n_queries)],
    )


def test_text_is_read_back_for_the_rows_asked_for(tmp_path: Path) -> None:
    text = _text(20, 3)

    manifest = write_dataset(
        tmp_path, "docs", _vectors(20), _vectors(3, seed=1), source=SOURCE, text=text
    )

    assert manifest.text is not None
    assert (manifest.text.field, manifest.text.missing) == ("body", 1)
    assert manifest.text.sha256 == _sha256_of(tmp_path / "docs" / "text.jsonl")
    assert read_passages(tmp_path, "docs", [7, 1, 0, 19]) == [text.base[i] for i in (7, 1, 0, 19)]
    # The held-out queries follow the base rows.
    assert read_passages(tmp_path, "docs", [20, 22]) == [text.queries[0], text.queries[2]]


def test_text_leaves_the_vectors_and_their_sha256_alone(tmp_path: Path) -> None:
    base, queries = _vectors(6), _vectors(2, seed=1)

    without = write_dataset(tmp_path, "without", base, queries, source=SOURCE)
    with_text = write_dataset(tmp_path, "with", base, queries, source=SOURCE, text=_text(6, 2))

    assert without.text is None
    assert with_text.sha256 == without.sha256
    assert not (tmp_path / "without" / "text.jsonl").exists()
    assert read_passages(tmp_path, "without", [0]) is None


def test_text_of_dropped_zero_rows_is_dropped_too(tmp_path: Path) -> None:
    base, queries = _vectors(6), _vectors(3, seed=1)
    base[[1, 2]] = 0.0
    queries[0] = 0.0
    text = _text(6, 3)

    manifest = write_dataset(tmp_path, "zeros", base, queries, source=SOURCE, text=text)

    assert manifest.text is not None
    assert manifest.text.missing == 0  # the one row without text was dropped
    kept = [text.base[i] for i in (0, 3, 4, 5)] + [text.queries[i] for i in (1, 2)]
    assert read_passages(tmp_path, "zeros", range(6)) == kept


def test_text_needs_one_passage_per_vector(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="19 passages for 20 base vectors"):
        write_dataset(
            tmp_path, "short", _vectors(20), _vectors(3), source=SOURCE, text=_text(19, 3)
        )

    assert not (tmp_path / "short").exists()


def test_text_changed_after_the_import_is_refused(tmp_path: Path) -> None:
    write_dataset(tmp_path, "edited", _vectors(5), _vectors(2), source=SOURCE, text=_text(5, 2))
    read_passages(tmp_path, "edited", [0])
    path = tmp_path / "edited" / "text.jsonl"
    before = path.stat().st_mtime_ns
    path.write_text(path.read_text().replace("query 0", "query 9"))
    # A real edit has a later time (see test_sample_detects_files_changed_after_import).
    os.utime(path, ns=(before + 1_000_000_000, before + 1_000_000_000))

    with pytest.raises(StoredDatasetError, match="import it again"):
        read_passages(tmp_path, "edited", [0])


def test_text_file_missing_after_the_import_is_refused(tmp_path: Path) -> None:
    write_dataset(tmp_path, "gone", _vectors(5), _vectors(2), source=SOURCE, text=_text(5, 2))
    (tmp_path / "gone" / "text.jsonl").unlink()

    with pytest.raises(StoredDatasetError, match="import it again"):
        read_passages(tmp_path, "gone", [0])


def test_remove_deletes_the_link_and_not_what_it_points_to(tmp_path: Path) -> None:
    base = np.random.default_rng(0).standard_normal((10, 3))
    source = Source(kind="file", origin="x.npy", public=False)
    write_dataset(tmp_path / "elsewhere", "mine", base, base[:2], source=source)
    root = tmp_path / "data"
    root.mkdir()
    (root / "mine").symlink_to(tmp_path / "elsewhere" / "mine")

    remove_dataset(root, "mine")

    assert list(root.iterdir()) == []
    assert (tmp_path / "elsewhere" / "mine" / "base.npy").is_file()


def test_a_dataset_with_a_broken_manifest_can_be_removed(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "manifest.json").write_text("not json")

    remove_dataset(tmp_path, "mine")

    assert not folder.exists()


def test_remove_refuses_what_is_no_dataset(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()

    with pytest.raises(FileNotFoundError, match="no stored dataset 'folder'"):
        remove_dataset(tmp_path, "folder")
    with pytest.raises(ValueError, match="invalid dataset name"):
        remove_dataset(tmp_path / "folder", "..")
    assert (tmp_path / "folder").is_dir()
