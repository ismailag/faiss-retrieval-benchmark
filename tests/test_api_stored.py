"""The playground API on stored datasets: listing, t-SNE map points and full-dimension search."""

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench import retrieval
from vecbench.api import create_app
from vecbench.datasets import make_dataset
from vecbench.playground import (
    LIMITS,
    HnswSearch,
    StoredPlayground,
    compare_stored,
    stored_preservation,
    stored_view,
)
from vecbench.search import HnswParams
from vecbench.store import Passage, Source, SourceHnsw, SourceText, read_manifest, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
PUBLIC = Source(
    kind="ann-benchmarks", origin="glove-100-angular", public=True, url="http://x", license="L"
)
VIEW: dict[str, Any] = {"dim": 2, "seed": 3, "n_points": 1_200}
SEARCH: dict[str, Any] = {
    "dataset": VIEW,
    "query": [5.0, 5.0],
    "k": 10,
    "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 64},
}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    for name, source, seed in (("mine", PRIVATE, 5), ("glove-like", PUBLIC, 6)):
        vectors = make_dataset(
            n_base=1_500, n_queries=30, dim=12, n_clusters=8, spread=0.6, seed=seed
        )
        hnsw = SourceHnsw(m=24, ef_construction=128) if name == "mine" else None
        write_dataset(root, name, vectors.base, vectors.queries, source=source, source_hnsw=hnsw)
    (root / ".downloads").mkdir()
    (root / "not-a-dataset").mkdir()
    return root


@pytest.fixture
def stored_client(data_dir: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))


def test_datasets_lists_stored_datasets_without_their_origin(stored_client: TestClient) -> None:
    response = stored_client.get("/api/playground/datasets")

    assert response.status_code == 200
    # The queries came with the source, so they are not among the vectors to find.
    sizes = {"dim": 12, "n_base": 1_500, "n_queries": 30, "n_vectors": 1_500, "n_searched": 1_500}
    no_text = {"has_text": False, "question_model": None, "live": None}
    assert response.json() == [
        {**sizes, "name": "glove-like", "public": True, "source_hnsw": None, **no_text},
        {
            **sizes,
            "name": "mine",
            "public": False,
            "source_hnsw": {"m": 24, "ef_construction": 128},
            **no_text,
        },
    ]
    assert "private-host" not in response.text


def test_datasets_is_empty_without_a_data_folder(tmp_path: Path) -> None:
    client = TestClient(create_app(results_dir=tmp_path / "r", data_dir=tmp_path / "absent"))

    assert client.get("/api/playground/datasets").json() == []


def test_points_are_the_map_of_the_sample(stored_client: TestClient, data_dir: Path) -> None:
    response = stored_client.get("/api/playground/stored/mine/points", params=VIEW)
    view = stored_view(StoredPlayground(root=data_dir, name="mine", seed=3, n_points=1_200))

    assert response.status_code == 200
    body = response.json()
    np.testing.assert_allclose(body["points"], view.points)
    assert set(body) == {
        "metric",
        "points",
        "rows",
        "quality",
        "quality_queries",
        "dataset_dim",
        "n_searched",
        "n_stored",
    }
    assert body["rows"] == view.rows.tolist()
    assert body["quality"] == [
        {
            "k": q.k,
            "recall": q.recall,
            "trustworthiness": q.trustworthiness,
            "continuity": q.continuity,
        }
        for q in view.quality.by_k
    ]
    assert body["quality_queries"] == view.quality.n_queries == 1_000
    assert body["dataset_dim"] == 12
    assert (body["n_searched"], body["n_stored"]) == (1_500, 1_500)
    assert body["metric"] == "cosine"
    assert stored_client.get("/api/playground/stored/mine/points", params=VIEW).json() == body


def test_points_in_3d(stored_client: TestClient) -> None:
    body = stored_client.get("/api/playground/stored/mine/points", params={**VIEW, "dim": 3}).json()

    assert {len(p) for p in body["points"]} == {3}
    assert [q["k"] for q in body["quality"]] == [5, 10, 20, 50]
    assert all(0.0 < q["recall"] <= 1.0 for q in body["quality"])


def test_search_matches_the_playground_comparison(
    stored_client: TestClient, data_dir: Path
) -> None:
    response = stored_client.post("/api/playground/stored/mine/search", json=SEARCH)
    spec = StoredPlayground(root=data_dir, name="mine", seed=3, n_points=1_200)
    approx = HnswSearch(params=HnswParams(m=16, ef_construction=100), ef_search=64)
    expected = compare_stored(spec, (5.0, 5.0), k=10, approx=approx)

    assert response.status_code == 200
    body = response.json()
    assert body["metric"] == "cosine"
    assert body["exact"]["ids"] == expected.exact.ids
    np.testing.assert_allclose(body["exact"]["scores"], expected.exact.scores)
    assert body["query"] == [5.0, 5.0]
    assert body["recall"] == expected.recall
    assert body["map_recall"] == expected.map_recall
    assert body["n_searched"] == 1_500
    assert expected.positions is not None
    assert {p["row"]: tuple(p["point"]) for p in body["positions"]} == expected.positions
    assert body["ivf"] is None


def test_ivf_search_returns_cell_centers_on_the_map(stored_client: TestClient) -> None:
    body = {**SEARCH, "hnsw": None, "ivf": {"nlist": 16, "nprobe": 2}}

    response = stored_client.post("/api/playground/stored/mine/search", json=body)

    assert response.status_code == 200
    cells = response.json()["ivf"]
    assert len(cells["centroids"]) == 16
    assert {len(c) for c in cells["centroids"]} == {2}
    assert len(cells["cell_of_point"]) == 1_200


def test_preservation_counts_every_drawn_vectors_kept_neighbors(
    stored_client: TestClient, data_dir: Path
) -> None:
    response = stored_client.get("/api/playground/stored/mine/preservation", params=VIEW)
    spec = StoredPlayground(root=data_dir, name="mine", seed=3, n_points=1_200)
    expected = stored_preservation(spec)

    assert response.status_code == 200
    body = response.json()
    assert (body["n_points"], body["k_max"], body["smoothing_dots"]) == (1_200, 200, 15)
    kept = np.frombuffer(base64.b64decode(body["kept"]), dtype=np.uint8).reshape(1_200, 200)
    np.testing.assert_array_equal(kept, expected.kept)
    dots = np.frombuffer(base64.b64decode(body["nearest_dots"]), dtype="<u2").reshape(1_200, 15)
    points = stored_view(spec).points
    for i in (0, 1_199):
        by_distance = np.argsort(((points - points[i]) ** 2).sum(axis=1))
        assert dots[i].tolist() == [int(j) for j in by_distance if j != i][:15]


def test_preservation_agrees_with_the_quality_of_the_same_map(stored_client: TestClient) -> None:
    quality = stored_client.get("/api/playground/stored/mine/points", params=VIEW).json()
    body = stored_client.get("/api/playground/stored/mine/preservation", params=VIEW).json()
    kept = np.frombuffer(base64.b64decode(body["kept"]), dtype=np.uint8).reshape(1_200, 200)

    for q in quality["quality"]:
        first = kept[: quality["quality_queries"], q["k"] - 1]
        assert first.mean() / q["k"] == pytest.approx(q["recall"])
        assert body["mean_recall"][q["k"] - 1] == pytest.approx(kept[:, q["k"] - 1].mean() / q["k"])


def test_preservation_of_a_small_sample_stops_below_half_of_it(stored_client: TestClient) -> None:
    params = {**VIEW, "n_points": 100}

    body = stored_client.get("/api/playground/stored/mine/preservation", params=params).json()

    assert (body["n_points"], body["k_max"], len(body["mean_recall"])) == (100, 49, 49)


def test_neighborhood_splits_into_the_counts_of_the_preservation(
    stored_client: TestClient,
) -> None:
    kept = stored_client.get("/api/playground/stored/mine/preservation", params=VIEW).json()["kept"]
    counts = np.frombuffer(base64.b64decode(kept), dtype=np.uint8).reshape(1_200, 200)

    for row in (0, 600, 1_199):
        response = stored_client.get(
            "/api/playground/stored/mine/neighborhood", params={**VIEW, "row": row}
        )

        assert response.status_code == 200
        body = response.json()
        assert (body["row"], body["k_max"]) == (row, 200)
        vectors, dots = body["vectors"], body["dots"]
        assert row not in vectors["ids"] + dots["ids"]
        assert vectors["similarities"] == sorted(vectors["similarities"], reverse=True)
        for k in (1, 10, 200):
            preserved = [
                i
                for i, r in zip(vectors["ids"][:k], vectors["other_ranks"][:k], strict=True)
                if r <= k
            ]
            assert len(preserved) == counts[row, k - 1]
            assert set(preserved) == set(vectors["ids"][:k]) & set(dots["ids"][:k])


def test_neighborhood_of_a_dataset_without_text_has_none(stored_client: TestClient) -> None:
    body = stored_client.get(
        "/api/playground/stored/mine/neighborhood", params={**VIEW, "row": 0}
    ).json()

    assert body["passage"] is None
    assert body["vectors"]["excerpts"] is None
    assert body["dots"]["excerpts"] is None


def _text_client(root: Path) -> TestClient:
    """A dataset "docs" of 150 vectors; the text of row i starts with "text i" and is long."""
    vectors = make_dataset(n_base=150, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    base = [Passage(f"point-{i}", f"text {i}\n\n  of <b> {'x' * 500}") for i in range(150)]
    base[7] = Passage("point-7", None)
    text = SourceText(field="body", base=base, queries=[Passage(f"q{i}", "q") for i in range(5)])
    write_dataset(root / "data", "docs", vectors.base, vectors.queries, source=PRIVATE, text=text)
    return TestClient(create_app(results_dir=root / "r", data_dir=root / "data"))


def test_neighborhood_gives_the_text_behind_each_sampled_vector(tmp_path: Path) -> None:
    client = _text_client(tmp_path)
    params = {**VIEW, "n_points": 100}
    # Rows of the sample are not rows of the dataset: the text must follow the sampled vector.
    ids = client.get("/api/playground/stored/docs/points", params=params).json()["rows"]
    assert ids != list(range(100))

    for row in (0, 99):
        body = client.get(
            "/api/playground/stored/docs/neighborhood", params={**params, "row": row}
        ).json()

        assert body["passage"]["id"] == f"point-{ids[row]}"
        assert body["passage"]["text"] == f"text {ids[row]}\n\n  of <b> {'x' * 500}"
        for near in (body["vectors"], body["dots"]):
            assert len(near["excerpts"]) == len(near["ids"])
            for i, excerpt in zip(near["ids"], near["excerpts"], strict=True):
                if ids[i] == 7:
                    assert excerpt is None
                else:
                    assert excerpt.startswith(f"text {ids[i]} of <b> xxx")
                    assert len(excerpt) <= 160


def test_neighborhood_of_a_vector_without_text(tmp_path: Path) -> None:
    client = _text_client(tmp_path)
    # Every base vector is in this sample, so row 7 is point-7.
    params = {**VIEW, "n_points": 150, "row": 7}

    body = client.get("/api/playground/stored/docs/neighborhood", params=params).json()

    assert body["passage"] == {"id": "point-7", "text": None}


def _weak_search(n_points: int) -> dict[str, Any]:
    """A search whose two result lists differ: IVF scans 1 of 2 cells and k is large."""
    return {
        "dataset": {**VIEW, "n_points": n_points},
        "query": [0.0, 0.0],
        "k": 50,
        "ivf": {"nlist": 2, "nprobe": 1},
    }


def test_search_gives_the_text_of_every_result(tmp_path: Path) -> None:
    client = _text_client(tmp_path)

    body = client.post("/api/playground/stored/docs/search", json=_weak_search(100)).json()

    rows = sorted({*body["exact"]["ids"], *body["approx"]["ids"]})
    assert body["missed_ids"], "the search must miss, or the exact ids alone would do"
    assert [p["row"] for p in body["passages"]] == rows
    for passage in body["passages"]:
        stored = passage["row"]
        text = None if stored == 7 else f"text {stored}\n\n  of <b> {'x' * 500}"
        assert (passage["id"], passage["text"]) == (f"point-{stored}", text)


def test_search_of_a_dataset_without_text_has_no_passages(stored_client: TestClient) -> None:
    response = stored_client.post("/api/playground/stored/mine/search", json=SEARCH)

    assert response.status_code == 200
    assert response.json()["passages"] is None


@pytest.mark.parametrize("action", ["neighborhood", "search"])
def test_changed_text_is_a_server_error(tmp_path: Path, action: str) -> None:
    client = _text_client(tmp_path)
    (tmp_path / "data" / "docs" / "text.jsonl").write_text("{}\n")

    if action == "search":
        response = client.post("/api/playground/stored/docs/search", json=_weak_search(100))
    else:
        response = client.get(
            "/api/playground/stored/docs/neighborhood", params={**VIEW, "n_points": 100, "row": 0}
        )

    assert response.status_code == 500
    assert "import it again" in response.json()["detail"]


@pytest.mark.parametrize("row", [-1, 1_200, "x", None])
def test_neighborhood_rejects_a_row_outside_the_sample(
    stored_client: TestClient, row: object
) -> None:
    params = {**VIEW, "row": row} if row is not None else VIEW

    response = stored_client.get("/api/playground/stored/mine/neighborhood", params=params)

    assert response.status_code == 422


def test_every_dot_id_fits_the_16_bits_it_is_sent_in() -> None:
    assert LIMITS.n_points.max <= 2**16


def test_unknown_dataset_is_404(stored_client: TestClient) -> None:
    for response in (
        stored_client.get("/api/playground/stored/absent/preservation", params=VIEW),
        stored_client.get("/api/playground/stored/absent/neighborhood", params={**VIEW, "row": 0}),
        stored_client.get("/api/playground/stored/absent/points", params=VIEW),
        stored_client.post("/api/playground/stored/absent/search", json=SEARCH),
    ):
        assert response.status_code == 404
        assert "absent" in response.json()["detail"]


@pytest.mark.parametrize("name", ["..", "UPPER", "-lead", "a b", "x" * 65])
def test_invalid_dataset_name_is_rejected(stored_client: TestClient, name: str) -> None:
    response = stored_client.get(f"/api/playground/stored/{name}/points", params=VIEW)

    assert response.status_code in (404, 422)
    assert response.status_code != 500


@pytest.mark.parametrize(
    "body",
    [
        {**SEARCH, "query": [5.0, 5.0, 5.0]},
        {**SEARCH, "query": [5.0]},
        {**SEARCH, "query": []},
        {**SEARCH, "hnsw": None, "ivf": {"nlist": 39, "nprobe": 1}},
        {**SEARCH, "hnsw": None},
        {**SEARCH, "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 5}},
        {**SEARCH, "dataset": {**VIEW, "dim": 4}},
    ],
    ids=["3-d-query", "1-d-query", "no-query", "too-many-cells", "no-index", "ef-below-k", "dim-4"],
)
def test_search_rejects_invalid_requests(stored_client: TestClient, body: dict[str, Any]) -> None:
    response = stored_client.post("/api/playground/stored/mine/search", json=body)

    assert response.status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "1e400"])
def test_search_rejects_non_finite_query(stored_client: TestClient, token: str) -> None:
    raw = json.dumps({**SEARCH, "query": ["X", 0.0]}).replace('"X"', token)

    response = stored_client.post(
        "/api/playground/stored/mine/search",
        content=raw,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_a_stored_search_accepts_the_settings_of_a_vector_database(
    stored_client: TestClient,
) -> None:
    """The limits for synthetic points are lower; there the graph is built per request."""
    strong = {**SEARCH, "hnsw": {"m": 64, "ef_construction": 256, "ef_search": 1_024}}
    synthetic = {"seed": 1, "n_points": 200, "n_clusters": 3, "spread": 0.1}

    assert stored_client.post("/api/playground/stored/mine/search", json=strong).status_code == 200
    assert (
        stored_client.post(
            "/api/playground/search", json={**strong, "dataset": synthetic}
        ).status_code
        == 422
    )


def test_search_above_the_limit_names_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retrieval, "MAX_SEARCHED", 120)
    client = _text_client(tmp_path)
    url = "/api/playground/stored/docs"

    (listed,) = client.get("/api/playground/datasets").json()
    points = client.get(f"{url}/points", params={**VIEW, "n_points": 110}).json()
    found = client.post(f"{url}/search", json=_weak_search(110)).json()

    searched = set(retrieval.searched_rows(read_manifest(tmp_path / "data", "docs")).tolist())
    assert (listed["n_searched"], listed["n_vectors"]) == (120, 150)
    assert (points["n_searched"], points["n_stored"]) == (120, 150)
    assert found["n_searched"] == 120
    # A dot that no search can find would mislead, so the map draws searched vectors only.
    assert set(points["rows"]) < searched
    assert {*found["exact"]["ids"], *found["approx"]["ids"]} <= searched


def test_changed_files_are_a_server_error(tmp_path: Path) -> None:
    vectors = make_dataset(n_base=200, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    write_dataset(tmp_path / "data", "edited", vectors.base, vectors.queries, source=PRIVATE)
    np.save(tmp_path / "data" / "edited" / "queries.npy", vectors.queries[::-1].copy())
    client = TestClient(create_app(results_dir=tmp_path / "r", data_dir=tmp_path / "data"))

    params = {**VIEW, "n_points": 100}
    for route, query in (
        ("points", params),
        ("preservation", params),
        ("neighborhood", {**params, "row": 0}),
    ):
        response = client.get(f"/api/playground/stored/edited/{route}", params=query)
        assert response.status_code == 500
        assert "import it again" in response.json()["detail"]
