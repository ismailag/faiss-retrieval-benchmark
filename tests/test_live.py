"""The live test: one search on the real source of a copy, compared with its exact answer."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_qdrant import serve_qdrant
from qdrant_client import QdrantClient, models

from vecbench.databases import Hit, import_qdrant
from vecbench.live import LiveResult, compare, live_problem, live_search
from vecbench.sources import SourceError
from vecbench.store import Manifest, Source, StoredEmbedding, StoredText, read_manifest

QUERY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _collection(
    distance: models.Distance = models.Distance.DOT, *, name: str | None = None, n: int = 40
) -> QdrantClient:
    """Points 0 to n-1 with the texts "text 0" to "text n-1". The search for ``QUERY`` finds them
    in this order, and point i has the score 1 - i / 100."""
    params = models.VectorParams(size=4, distance=distance)
    client = QdrantClient(":memory:")
    client.create_collection("docs", vectors_config=params if name is None else {name: params})
    vectors = [[1 - i / 100, 0.1, 0.0, 0.0] for i in range(n)]
    client.upsert(
        "docs",
        points=[
            models.PointStruct(
                id=i,
                vector=v if name is None else {name: v},
                payload={"body": f"text {i}", "secret": "x"},
            )
            for i, v in enumerate(vectors)
        ],
    )
    return client


def _copy(url: str, root: Path, **changes: Any) -> Manifest:
    choice = {"url": url, "collection": "docs", "vector_name": None, "text_field": "body"}
    return import_qdrant(**{**choice, "root": root, "name": "mine", **changes})


def _search(manifest: Manifest, **changes: Any) -> LiveResult:
    return live_search(manifest, QUERY, **{"k": 5, **changes})


def test_the_lost_texts_are_those_that_only_the_exact_search_finds(tmp_path: Path) -> None:
    with serve_qdrant(_collection(), loses=[1, 3], indexed=40) as url:
        result = _search(_copy(url, tmp_path))

    assert [(h.id, h.text) for h in result.exact] == [(i, f"text {i}") for i in range(5)]
    assert [h.score for h in result.exact] == pytest.approx([1.0, 0.99, 0.98, 0.97, 0.96])
    assert result.lost == [1, 3]
    assert [(h.rank, h.id, h.text) for h in result.instead] == [(4, 5, "text 5"), (5, 6, "text 6")]
    assert (result.n_points, result.n_indexed) == (40, 40)


def test_a_server_that_finds_every_text_lost_none(tmp_path: Path) -> None:
    with serve_qdrant(_collection()) as url:
        result = _search(_copy(url, tmp_path))

    assert (result.lost, result.instead) == ([], [])
    assert result.n_indexed == 0


def test_the_source_is_asked_as_an_app_asks_it_and_once_exactly(tmp_path: Path) -> None:
    searches: list[dict[str, Any]] = []
    with serve_qdrant(_collection(name="dense"), searches=searches) as url:
        manifest = _copy(url, tmp_path, vector_name="dense")
        _search(manifest)
        _search(manifest, hnsw_ef=64)

    shared = {
        "query": {"nearest": [1.0, 0.0, 0.0, 0.0]},
        "using": "dense",
        "limit": 5,
        "with_payload": ["body"],
    }
    exact = {**shared, "params": {"exact": True, "quantization": {"ignore": True}}}
    # Without a value for hnsw_ef the server uses its own.
    assert searches == [shared, exact, {**shared, "params": {"hnsw_ef": 64}}, exact]


def test_the_live_source_is_searched_not_the_copy(tmp_path: Path) -> None:
    qdrant = _collection()
    with serve_qdrant(qdrant) as url:
        manifest = _copy(url, tmp_path)
        new = models.PointStruct(id=99, vector=[2.0, 0.0, 0.0, 0.0], payload={"body": "new"})
        qdrant.upsert("docs", points=[new])
        qdrant.delete("docs", points_selector=[0])
        result = _search(manifest)

    assert [h.text for h in result.exact] == ["new", "text 1", "text 2", "text 3", "text 4"]
    assert result.lost == []


def _hits(*pairs: tuple[int, float]) -> list[Hit]:
    return [Hit(id=i, score=score, text=None) for i, score in pairs]


def test_equal_scores_are_not_a_loss() -> None:
    exact = _hits((1, 0.9), (2, 0.8), (3, 0.7))

    lost, instead = compare(exact, _hits((1, 0.9), (2, 0.8), (4, 0.7)))
    assert (lost, instead) == ([], [])

    # One equal text makes up for one text only.
    lost, instead = compare(
        _hits((1, 0.9), (2, 0.7), (3, 0.7)), _hits((1, 0.9), (4, 0.7), (5, 0.6))
    )
    assert (lost, [(h.rank, h.id) for h in instead]) == ([3], [(3, 5)])


def test_a_short_answer_loses_the_rest() -> None:
    lost, instead = compare(_hits((1, 0.9), (2, 0.8), (3, 0.7)), _hits((2, 0.8)))

    assert (lost, instead) == ([1, 3], [])


@pytest.mark.parametrize("distance", [models.Distance.EUCLID, models.Distance.MANHATTAN])
def test_a_distance_that_depends_on_the_length_of_the_query_is_refused(
    tmp_path: Path, distance: models.Distance
) -> None:
    with serve_qdrant(_collection(distance)) as url:
        manifest = _copy(url, tmp_path)
        with pytest.raises(SourceError, match=f"uses {distance.value} distance"):
            _search(manifest)


def test_a_server_that_forbids_exact_search_is_named(tmp_path: Path) -> None:
    searches: list[dict[str, Any]] = []
    with serve_qdrant(_collection(), allow_exact=False, searches=searches) as url:
        manifest = _copy(url, tmp_path)
        with pytest.raises(SourceError, match=r"forbids exact search.*search_allow_exact"):
            _search(manifest)
    assert searches == []

    with serve_qdrant(_collection(), allow_exact=True) as url:
        assert _search(_copy(url, tmp_path / "allowed")).lost == []


def test_a_server_with_a_read_limit_is_named(tmp_path: Path) -> None:
    with serve_qdrant(_collection(), read_limit=True) as url:
        manifest = _copy(url, tmp_path)
        with pytest.raises(SourceError, match=r"limits how often.*try again in 7 s"):
            _search(manifest)


def test_a_collection_that_changed_its_vectors_is_named(tmp_path: Path) -> None:
    qdrant = _collection()
    with serve_qdrant(qdrant) as url:
        manifest = _copy(url, tmp_path)
        qdrant.delete_collection("docs")
        with pytest.raises(SourceError, match=r"cannot read .*docs.*exist"):
            _search(manifest)
        params = models.VectorParams(size=8, distance=models.Distance.COSINE)
        qdrant.create_collection("docs", vectors_config=params)
        with pytest.raises(SourceError, match=r"8 numbers.*copy has 4.*connect it again"):
            _search(manifest)


def test_only_a_copy_with_the_vectors_and_texts_of_its_source_has_a_live_test(
    tmp_path: Path,
) -> None:
    with serve_qdrant(_collection()) as url:
        copy = _copy(url, tmp_path)
        without_text = _copy(url, tmp_path, name="no-text", text_field=None)
    sha256 = "0" * 64
    embedded = copy.model_copy(
        update={"embedding": StoredEmbedding(model="m", sha256=sha256, truncated=0)}
    )
    text = StoredText(field="body", missing=0, sha256=sha256)
    file = copy.model_copy(
        update={"source": Source(kind="file", origin="x.npy", public=False), "text": text}
    )

    assert live_problem(copy) is None
    assert "made on this computer" in (live_problem(embedded) or "")
    assert "no texts" in (live_problem(without_text) or "")
    assert "not a copy of a Qdrant collection" in (live_problem(file) or "")
    for manifest in (embedded, without_text, file):
        with pytest.raises(ValueError, match="live test"):
            _search(manifest)
    assert read_manifest(tmp_path, "mine") == copy
