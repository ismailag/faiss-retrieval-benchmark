import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench.api import create_app
from vecbench.bench import run_benchmark
from vecbench.playground import DEFAULTS, LIMITS, PlaygroundDataset, generate
from vecbench.results import BenchConfig, BenchmarkResult, SyntheticDataset, write_result
from vecbench.search import HnswParams, IvfParams

DATASET: dict[str, Any] = {"seed": 7, "n_points": 1500, "n_clusters": 6, "spread": 0.15}
SEARCH: dict[str, Any] = {
    "dataset": DATASET,
    "query": [0.1, -0.2],
    "k": 10,
    "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 50},
}
IVF_SEARCH: dict[str, Any] = {
    "dataset": DATASET,
    "query": [0.1, -0.2],
    "k": 10,
    "ivf": {"nlist": 16, "nprobe": 2},
}


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    return tmp_path / "results"


@pytest.fixture
def client(results_dir: Path) -> TestClient:
    return TestClient(create_app(results_dir=results_dir))


def with_changes(base: dict[str, Any] = SEARCH, **changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(json.dumps(base))
    for dotted, value in changes.items():
        target = body
        *parents, leaf = dotted.split("__")
        for key in parents:
            target = target[key]
        target[leaf] = value
    return body


# --- health and config ---------------------------------------------------------------------


def test_health_reads_the_thread_setting_without_changing_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(n: int) -> None:
        raise AssertionError("GET /api/health must not change the FAISS thread setting")

    monkeypatch.setattr("vecbench.api.faiss.omp_set_num_threads", refuse)

    assert client.get("/api/health").status_code == 200


def test_search_turns_a_rule_the_request_model_misses_into_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise ValueError("nprobe must be between 1 and nlist (4), got 9")

    monkeypatch.setattr("vecbench.api.playground.compare", refuse)
    body = {
        "dataset": {"dim": 2, "seed": 7, "n_points": 500, "n_clusters": 4, "spread": 0.2},
        "query": [0.1, 0.2],
        "k": 5,
        "hnsw": {"m": 8, "ef_construction": 20, "ef_search": 10},
    }

    response = client.post("/api/playground/search", json=body)

    assert response.status_code == 422
    assert response.json()["detail"] == "nprobe must be between 1 and nlist (4), got 9"


def test_benchmark_route_declares_its_error_responses(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    responses = schema["paths"]["/api/benchmarks/{name}"]["get"]["responses"]

    for status in ("404", "500"):
        content = responses[status]["content"]["application/json"]["schema"]
        assert content == {"$ref": "#/components/schemas/ErrorResponse"}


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

    assert body["defaults"] == asdict(DEFAULTS)
    assert body["limits"] == asdict(LIMITS)
    assert {"nlist", "nprobe"} <= set(body["defaults"])
    assert body["metric"] == "l2"
    assert body["timing_repeats"] == 25
    assert body["min_points_per_cell"] == 39
    assert body["dimensions"] == [2, 3]
    assert body["defaults"]["dim"] == 2


# --- points --------------------------------------------------------------------------------


def test_points_match_the_generator_and_are_deterministic(client: TestClient) -> None:
    first = client.get("/api/playground/points", params=DATASET)
    second = client.get("/api/playground/points", params=DATASET)

    assert first.status_code == 200
    assert first.json() == second.json()
    expected = generate(PlaygroundDataset(**DATASET))
    np.testing.assert_allclose(first.json()["points"], expected.base)
    assert first.json()["cluster_ids"] == expected.base_clusters.tolist()


def test_points_default_to_2d(client: TestClient) -> None:
    points = client.get("/api/playground/points", params=DATASET).json()["points"]

    assert {len(p) for p in points} == {2}


def test_points_in_3d_match_the_generator(client: TestClient) -> None:
    response = client.get("/api/playground/points", params={**DATASET, "dim": 3})

    assert response.status_code == 200
    expected = generate(PlaygroundDataset(**DATASET, dim=3))
    np.testing.assert_allclose(response.json()["points"], expected.base)


@pytest.mark.parametrize(
    "params",
    [
        {**DATASET, "dim": 4},
        {**DATASET, "dim": 1},
        {**DATASET, "n_points": 10_001},
        {**DATASET, "n_points": 99},
        {**DATASET, "spread": 0},
        {k: v for k, v in DATASET.items() if k != "seed"},
    ],
    ids=["dim-4", "dim-1", "too-many-points", "too-few-points", "zero-spread", "missing-seed"],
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
        "approx_index",
        "exact",
        "approx",
        "matched_ids",
        "missed_ids",
        "incorrect_ids",
        "recall",
        "empty_slots",
        "ivf",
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
    assert (body["approx_index"], body["ivf"], body["empty_slots"]) == ("hnsw", None, 0)


def test_ivf_search_returns_the_scanned_cells(client: TestClient) -> None:
    response = client.post("/api/playground/search", json=IVF_SEARCH)

    assert response.status_code == 200
    body = response.json()
    assert body["approx_index"] == "ivf"
    cells = body["ivf"]
    assert len(cells["centroids"]) == 16
    assert len(cells["cell_of_point"]) == DATASET["n_points"]
    assert len(cells["searched_cells"]) == 2
    scanned = sum(cell in cells["searched_cells"] for cell in cells["cell_of_point"])
    assert cells["points_compared"] == 16 + scanned
    assert body["recall"] == len(body["matched_ids"]) / 10
    assert set(body["approx"]["ids"]) - set(body["exact"]["ids"]) == set(body["incorrect_ids"])


def test_ivf_search_with_empty_slots_returns_only_filled_slots(client: TestClient) -> None:
    # 1,500 points in 38 cells: about 39 points per cell, so one cell often holds fewer than 50.
    bodies = [
        client.post(
            "/api/playground/search",
            json=with_changes(
                IVF_SEARCH, query=[float(x), 0.0], k=50, ivf__nlist=38, ivf__nprobe=1
            ),
        ).json()
        for x in np.linspace(-1, 1, 9)
    ]

    with_empty = [b for b in bodies if b["empty_slots"] > 0]
    assert with_empty, "small cells should leave some result slots empty"
    for body in with_empty:
        assert len(body["approx"]["ids"]) == len(body["approx"]["distances"])
        assert len(body["approx"]["ids"]) == 50 - body["empty_slots"]
        assert len(body["missed_ids"]) == len(body["incorrect_ids"]) + body["empty_slots"]


def test_search_in_3d_returns_exact_neighbors(client: TestClient) -> None:
    query = [0.1, -0.2, 0.3]
    body = with_changes(dataset__dim=3, query=query)

    response = client.post("/api/playground/search", json=body)

    assert response.status_code == 200
    result = response.json()
    assert result["query"] == query
    base = generate(PlaygroundDataset(**DATASET, dim=3)).base.astype(np.float64)
    dist = np.linalg.norm(base - np.array(query), axis=1)
    assert result["exact"]["ids"] == np.argsort(dist, kind="stable")[:10].tolist()


def test_ivf_search_in_3d_returns_3d_cell_centers(client: TestClient) -> None:
    body = with_changes(IVF_SEARCH, dataset__dim=3, query=[0.1, -0.2, 0.3])

    response = client.post("/api/playground/search", json=body)

    assert response.status_code == 200
    centroids = response.json()["ivf"]["centroids"]
    assert len(centroids) == 16
    assert {len(c) for c in centroids} == {3}


@pytest.mark.parametrize(
    ("dim", "query", "message"),
    [
        (3, [0.1, 0.2], "query must have 3 coordinates"),
        (2, [0.1, 0.2, 0.3], "query must have 2 coordinates"),
        (3, [0.1, 0.2, 0.3, 0.4], "at most 3 items"),
    ],
    ids=["2-coordinates-for-3-d", "3-coordinates-for-2-d", "4-coordinates"],
)
def test_search_rejects_a_query_of_another_dimension(
    client: TestClient, dim: int, query: list[float], message: str
) -> None:
    response = client.post(
        "/api/playground/search", json=with_changes(dataset__dim=dim, query=query)
    )

    assert response.status_code == 422
    assert message in json.dumps(response.json())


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


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (with_changes(SEARCH, ivf={"nlist": 16, "nprobe": 1}), "exactly one of hnsw and ivf"),
        ({k: v for k, v in SEARCH.items() if k != "hnsw"}, "exactly one of hnsw and ivf"),
        (with_changes(IVF_SEARCH, ivf__nlist=8, ivf__nprobe=9), "nprobe must not exceed"),
        # 39 cells x 39 points = 1,521 > 1,500 points.
        (with_changes(IVF_SEARCH, ivf__nlist=39), "at least 39 points per cell"),
        (with_changes(IVF_SEARCH, ivf__nlist=257), "less than or equal to 256"),
        (with_changes(IVF_SEARCH, ivf__nprobe=0), "greater than or equal to 1"),
        (with_changes(IVF_SEARCH, ivf__extra=1), "Extra inputs"),
    ],
    ids=[
        "both-indexes",
        "no-index",
        "nprobe-above-nlist",
        "too-few-points-per-cell",
        "nlist-above-limit",
        "nprobe-zero",
        "extra-ivf-field",
    ],
)
def test_search_rejects_invalid_index_choices(
    client: TestClient, body: dict[str, Any], message: str
) -> None:
    response = client.post("/api/playground/search", json=body)

    assert response.status_code == 422
    assert message in json.dumps(response.json())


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


def _tiny_result(preset: str = "full") -> BenchmarkResult:
    config = BenchConfig(
        preset=preset,
        dataset=SyntheticDataset(n_base=300, n_queries=20, dim=8, n_clusters=3, spread=0.5, seed=1),
        k=5,
        runs=5,
        hnsw=[HnswParams(m=8, ef_construction=20)],
        ef_search=[5, 20],
        ivf=[IvfParams(nlist=4)],
        nprobe=[1, 4],
        build_threads=1,
        search_threads=1,
    )
    return run_benchmark(config)


def test_benchmarks_lists_every_publication_and_its_state(
    client: TestClient, results_dir: Path
) -> None:
    write_result(_tiny_result(), results_dir / "benchmark.json")
    (results_dir / "glove-100.json").write_text(json.dumps({"schema_version": 2}))

    response = client.get("/api/benchmarks")

    assert response.status_code == 200
    assert response.json() == [
        {"name": "glove-100", "status": "invalid", "dataset": None},
        {
            "name": "full",
            "status": "ok",
            "dataset": "Synthetic Gaussian clusters (3 clusters, spread 0.5, seed 1)",
        },
    ]


def test_benchmarks_lists_missing_results(client: TestClient) -> None:
    statuses = [b["status"] for b in client.get("/api/benchmarks").json()]

    assert statuses == ["missing", "missing"]


def test_benchmark_returns_the_result_file(client: TestClient, results_dir: Path) -> None:
    write_result(_tiny_result(), results_dir / "benchmark.json")

    response = client.get("/api/benchmarks/full")

    assert response.status_code == 200
    body = response.json()
    assert body == json.loads((results_dir / "benchmark.json").read_text())
    assert [i["kind"] for i in body["indexes"]] == ["flat", "hnsw", "ivf"]
    assert [c["nprobe"] for c in body["indexes"][2]["searches"]] == [1, 4]


def test_benchmark_missing_file_returns_404_with_the_command(client: TestClient) -> None:
    response = client.get("/api/benchmarks/glove-100")

    assert response.status_code == 404
    assert "vecbench bench --published" in response.json()["detail"]


@pytest.mark.parametrize(
    "content",
    [json.dumps({"schema_version": 2}).encode(), b"\xff\xfe\x00 binary"],
    ids=["old-schema", "not-utf8"],
)
def test_benchmark_invalid_file_returns_500_without_paths(
    client: TestClient, results_dir: Path, content: bytes
) -> None:
    results_dir.mkdir(parents=True)
    (results_dir / "benchmark.json").write_bytes(content)

    response = client.get("/api/benchmarks/full")

    assert response.status_code == 500
    assert "vecbench bench" in response.json()["detail"]
    assert str(results_dir) not in response.text


def test_benchmark_unreadable_file_returns_500_with_the_command(
    client: TestClient, results_dir: Path
) -> None:
    (results_dir / "benchmark.json").mkdir(parents=True)

    response = client.get("/api/benchmarks/full")

    assert response.status_code == 500
    assert "vecbench bench" in response.json()["detail"]
    assert client.get("/api/benchmarks").json()[1]["status"] == "invalid"


def test_benchmark_from_another_preset_is_invalid(client: TestClient, results_dir: Path) -> None:
    write_result(_tiny_result(preset="smoke"), results_dir / "benchmark.json")

    assert client.get("/api/benchmarks/full").status_code == 500
    assert client.get("/api/benchmarks").json()[1]["status"] == "invalid"


@pytest.mark.parametrize("name", ["smoke", "benchmark.json", "..%2Fbenchmark.json", "FULL"])
def test_benchmark_serves_published_names_only(
    client: TestClient, results_dir: Path, name: str
) -> None:
    # A result file that exists but is not published is never served.
    write_result(_tiny_result(preset="smoke"), results_dir / "smoke.json")
    write_result(_tiny_result(), results_dir / "benchmark.json")

    response = client.get(f"/api/benchmarks/{name}")

    assert response.status_code == 404
    assert "indexes" not in response.text


def test_serves_the_built_web_app_next_to_the_api(results_dir: Path, tmp_path: Path) -> None:
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>vecbench test page</title>")
    (web / "assets" / "app.js").write_text("console.log('app')")
    client = TestClient(create_app(results_dir=results_dir, web_dir=web))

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
        "/api/benchmarks",
        "/api/benchmarks/{name}",
    }
    assert "/api/benchmark" not in paths
