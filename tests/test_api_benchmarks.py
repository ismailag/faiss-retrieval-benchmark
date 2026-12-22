import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vecbench.api import create_app
from vecbench.bench import run_benchmark
from vecbench.results import BenchConfig, BenchmarkResult, SyntheticDataset, write_result
from vecbench.search import HnswParams, IvfParams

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
    client = TestClient(
        create_app(results_dir=results_dir, data_dir=tmp_path / "data", web_dir=web)
    )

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
