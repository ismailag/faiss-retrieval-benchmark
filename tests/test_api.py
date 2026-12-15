import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench.api import create_app
from vecbench.bench import BenchConfig, DatasetConfig, run_benchmark, write_result
from vecbench.playground import DEFAULTS, LIMITS, PlaygroundDataset, generate
from vecbench.search import HnswParams, IvfParams

DATASET: dict[str, Any] = {"seed": 7, "n_points": 1500, "n_clusters": 6, "spread": 0.15}
SEARCH: dict[str, Any] = {
    "dataset": DATASET,
    "query": [0.1, -0.2],
    "k": 10,
    "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 50},
}


@pytest.fixture
def results_path(tmp_path: Path) -> Path:
    return tmp_path / "results" / "benchmark.json"


@pytest.fixture
def client(results_path: Path) -> TestClient:
    return TestClient(create_app(results_path=results_path))


def with_changes(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(json.dumps(SEARCH))
    for dotted, value in changes.items():
        target = body
        *parents, leaf = dotted.split("__")
        for key in parents:
            target = target[key]
        target[leaf] = value
    return body


# --- health and config ---------------------------------------------------------------------


def test_health_reports_versions_and_single_thread(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["faiss_version"]
    assert body["numpy_version"] == np.__version__
    assert body["omp_threads"] == 1


def test_config_exposes_defaults_and_limits(client: TestClient) -> None:
    body = client.get("/api/playground/config").json()

    assert body["defaults"] == DEFAULTS
    assert body["limits"] == {k: {"min": v.min, "max": v.max} for k, v in LIMITS.items()}
    assert body["metric"] == "l2"
    assert body["timing_repeats"] == 25


# --- points --------------------------------------------------------------------------------


def test_points_match_the_generator_and_are_deterministic(client: TestClient) -> None:
    first = client.get("/api/playground/points", params=DATASET)
    second = client.get("/api/playground/points", params=DATASET)

    assert first.status_code == 200
    assert first.json() == second.json()
    expected = generate(PlaygroundDataset(**DATASET))
    np.testing.assert_allclose(first.json()["points"], expected.base)
    assert first.json()["cluster_ids"] == expected.base_clusters.tolist()


@pytest.mark.parametrize(
    "params",
    [
        {**DATASET, "n_points": 10_001},
        {**DATASET, "n_points": 99},
        {**DATASET, "spread": 0},
        {k: v for k, v in DATASET.items() if k != "seed"},
    ],
    ids=["too-many-points", "too-few-points", "zero-spread", "missing-seed"],
)
def test_points_reject_invalid_parameters(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/api/playground/points", params=params).status_code == 422


# --- search --------------------------------------------------------------------------------


def test_search_returns_exact_neighbors_and_classification(client: TestClient) -> None:
    response = client.post("/api/playground/search", json=SEARCH)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "metric",
        "k",
        "query",
        "exact",
        "approx",
        "matched_ids",
        "missed_ids",
        "incorrect_ids",
        "recall",
        "timing_us",
    }
    base = generate(PlaygroundDataset(**DATASET)).base.astype(np.float64)
    dist = np.linalg.norm(base - np.array(SEARCH["query"]), axis=1)
    expected = np.argsort(dist, kind="stable")[:10]
    assert body["exact"]["ids"] == expected.tolist()
    np.testing.assert_allclose(body["exact"]["distances"], dist[expected], rtol=1e-5, atol=1e-6)
    assert body["recall"] == len(body["matched_ids"]) / 10
    assert set(body["matched_ids"]) | set(body["missed_ids"]) == set(body["exact"]["ids"])
    assert body["timing_us"]["repeats"] == 25


def test_search_with_weak_graph_reports_misses(client: TestClient) -> None:
    misses = 0
    for x in np.linspace(-1, 1, 5):
        for y in np.linspace(-1, 1, 5):
            body = client.post(
                "/api/playground/search",
                json=with_changes(
                    query=[float(x), float(y)],
                    hnsw__m=2,
                    hnsw__ef_construction=4,
                    hnsw__ef_search=10,
                ),
            ).json()
            misses += len(body["missed_ids"])
            assert len(body["missed_ids"]) == len(body["incorrect_ids"])
    assert misses > 0


@pytest.mark.parametrize(
    "changes",
    [
        {"k": 0},
        {"k": 51},
        {"hnsw__ef_search": 5},
        {"hnsw__m": 33},
        {"hnsw__ef_construction": 201},
        {"query": [0.1]},
        {"dataset__seed": -1},
        {"unexpected": True},
    ],
    ids=[
        "k-zero",
        "k-above-limit",
        "ef-below-k",
        "m-above-limit",
        "ef-construction-above-limit",
        "query-one-value",
        "negative-seed",
        "extra-field",
    ],
)
def test_search_rejects_invalid_requests(client: TestClient, changes: dict[str, Any]) -> None:
    response = client.post("/api/playground/search", json=with_changes(**changes))

    assert response.status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "1e400"])
def test_search_rejects_non_finite_query(client: TestClient, token: str) -> None:
    raw = json.dumps(with_changes(query=["X", 0.0])).replace('"X"', token)

    response = client.post(
        "/api/playground/search", content=raw, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_search_accepts_the_largest_k_on_the_smallest_dataset(client: TestClient) -> None:
    body = with_changes(dataset__n_points=100, k=50, hnsw__ef_search=50)

    response = client.post("/api/playground/search", json=body)

    assert response.status_code == 200
    assert len(response.json()["exact"]["ids"]) == 50


# --- benchmark -----------------------------------------------------------------------------


def test_benchmark_returns_the_result_file(client: TestClient, results_path: Path) -> None:
    config = BenchConfig(
        preset="test",
        dataset=DatasetConfig(n_base=300, n_queries=20, dim=8, n_clusters=3, spread=0.5, seed=1),
        k=5,
        runs=5,
        hnsw=[HnswParams(m=8, ef_construction=20)],
        ef_search=[5, 20],
        ivf=[IvfParams(nlist=4)],
        nprobe=[1, 4],
        build_threads=1,
        search_threads=1,
    )
    write_result(run_benchmark(config), results_path)

    response = client.get("/api/benchmark")

    assert response.status_code == 200
    body = response.json()
    assert body == json.loads(results_path.read_text())
    assert [i["kind"] for i in body["indexes"]] == ["flat", "hnsw", "ivf"]
    assert [c["nprobe"] for c in body["indexes"][2]["searches"]] == [1, 4]


def test_benchmark_missing_file_returns_404_with_the_command(client: TestClient) -> None:
    response = client.get("/api/benchmark")

    assert response.status_code == 404
    assert "vecbench bench" in response.json()["detail"]


def test_benchmark_invalid_file_returns_500_without_paths(
    client: TestClient, results_path: Path
) -> None:
    results_path.parent.mkdir(parents=True)
    results_path.write_text(json.dumps({"schema_version": 2}))

    response = client.get("/api/benchmark")

    assert response.status_code == 500
    assert "vecbench bench" in response.json()["detail"]
    assert str(results_path.parent) not in response.text


def test_serves_the_built_web_app_next_to_the_api(results_path: Path, tmp_path: Path) -> None:
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>vecbench test page</title>")
    (web / "assets" / "app.js").write_text("console.log('app')")
    client = TestClient(create_app(results_path=results_path, web_dir=web))

    page = client.get("/")
    asset = client.get("/assets/app.js")
    health = client.get("/api/health")

    assert page.status_code == 200
    assert "vecbench test page" in page.text
    assert asset.status_code == 200
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert client.get("/../pyproject.toml").status_code == 404


def test_without_a_build_only_the_api_is_served(client: TestClient) -> None:
    assert client.get("/").status_code == 404
    assert client.get("/api/health").status_code == 200


def test_openapi_lists_every_route(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert set(paths) >= {
        "/api/health",
        "/api/playground/config",
        "/api/playground/points",
        "/api/playground/search",
        "/api/benchmark",
    }
