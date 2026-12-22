"""The playground API on stored datasets: listing, t-SNE map points and full-dimension search."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench.api import create_app
from vecbench.datasets import make_dataset
from vecbench.playground import HnswSearch, StoredPlayground, compare_stored, stored_view
from vecbench.search import HnswParams
from vecbench.store import Source, write_dataset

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
        write_dataset(root, name, vectors.base, vectors.queries, source=source)
    (root / ".downloads").mkdir()
    (root / "not-a-dataset").mkdir()
    return root


@pytest.fixture
def stored_client(data_dir: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))


def test_datasets_lists_stored_datasets_without_their_origin(stored_client: TestClient) -> None:
    response = stored_client.get("/api/playground/datasets")

    assert response.status_code == 200
    assert response.json() == [
        {"name": "glove-like", "dim": 12, "n_base": 1_500, "n_queries": 30},
        {"name": "mine", "dim": 12, "n_base": 1_500, "n_queries": 30},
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
        "quality",
        "quality_queries",
        "dataset_dim",
        "dataset_n_base",
    }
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
    assert body["dataset_n_base"] == 1_500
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
    assert body["ivf"] is None


def test_ivf_search_returns_cell_centers_on_the_map(stored_client: TestClient) -> None:
    body = {**SEARCH, "hnsw": None, "ivf": {"nlist": 16, "nprobe": 2}}

    response = stored_client.post("/api/playground/stored/mine/search", json=body)

    assert response.status_code == 200
    cells = response.json()["ivf"]
    assert len(cells["centroids"]) == 16
    assert {len(c) for c in cells["centroids"]} == {2}
    assert len(cells["cell_of_point"]) == 1_200


def test_unknown_dataset_is_404(stored_client: TestClient) -> None:
    for response in (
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
        {**SEARCH, "hnsw": None, "ivf": {"nlist": 31, "nprobe": 1}},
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


def test_changed_files_are_a_server_error(tmp_path: Path) -> None:
    vectors = make_dataset(n_base=200, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    write_dataset(tmp_path / "data", "edited", vectors.base, vectors.queries, source=PRIVATE)
    np.save(tmp_path / "data" / "edited" / "queries.npy", vectors.queries[::-1].copy())
    client = TestClient(create_app(results_dir=tmp_path / "r", data_dir=tmp_path / "data"))

    response = client.get("/api/playground/stored/edited/points", params={**VIEW, "n_points": 100})

    assert response.status_code == 500
    assert "import it again" in response.json()["detail"]
