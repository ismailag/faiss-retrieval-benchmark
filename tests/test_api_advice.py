"""The playground API gives the advice that ``vecbench advise`` measured for a stored dataset."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vecbench.advice import advice_path, advise
from vecbench.api import create_app
from vecbench.bench import run_benchmark, sweep_for
from vecbench.datasets import make_dataset
from vecbench.results import BenchmarkResult, write_result
from vecbench.store import Manifest, Source, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
URL = "/api/playground/stored/{}/advice"


def _store(root: Path, name: str, seed: int) -> Manifest:
    data = make_dataset(n_base=200, n_queries=10, dim=6, n_clusters=4, spread=0.5, seed=seed)
    return write_dataset(root, name, data.base, data.queries, source=PRIVATE)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """ "docs" has advice; "fresh" has none yet; "changed" has the advice of other vectors."""
    root = tmp_path_factory.mktemp("data")
    result = run_benchmark(sweep_for(_store(root, "docs", seed=1)), data_root=root)
    write_result(result, advice_path(root, "docs"))
    _store(root, "fresh", seed=2)
    _store(root, "changed", seed=3)
    write_result(result, advice_path(root, "changed"))
    return root


@pytest.fixture
def client(data_dir: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))


@pytest.mark.parametrize("target", [0.9, 0.95])
def test_advice_is_that_of_the_measured_result(
    client: TestClient, data_dir: Path, target: float
) -> None:
    response = client.get(URL.format("docs"), params={"target_recall": target})

    assert response.status_code == 200
    result = BenchmarkResult.model_validate_json(advice_path(data_dir, "docs").read_bytes())
    assert response.json() == advise(result, target).model_dump(mode="json")
    assert "private-host" not in response.text


def test_the_default_recall_target_is_the_commands(client: TestClient) -> None:
    assert client.get(URL.format("docs")).json()["target_recall"] == 0.95


def test_a_dataset_without_advice_answers_with_the_command(client: TestClient) -> None:
    response = client.get(URL.format("fresh"))

    assert response.status_code == 404
    assert "vecbench advise --dataset fresh" in response.json()["detail"]


def test_advice_for_other_vectors_is_a_conflict(client: TestClient) -> None:
    response = client.get(URL.format("changed"))

    assert response.status_code == 409
    assert "vecbench advise --dataset changed" in response.json()["detail"]


def test_advice_for_a_missing_dataset_is_404(client: TestClient) -> None:
    response = client.get(URL.format("absent"))

    assert response.status_code == 404
    assert "no stored dataset" in response.json()["detail"]


def test_an_unusable_advice_file_is_a_server_error(tmp_path: Path) -> None:
    _store(tmp_path, "docs", seed=1)
    advice_path(tmp_path, "docs").parent.mkdir()
    advice_path(tmp_path, "docs").write_text("{}")
    client = TestClient(create_app(results_dir=tmp_path / "results", data_dir=tmp_path))

    response = client.get(URL.format("docs"))

    assert response.status_code == 500
    assert "vecbench advise --dataset docs" in response.json()["detail"]


@pytest.mark.parametrize("target", ["0", "1.01", "nan", "x"])
def test_an_invalid_recall_target_is_rejected(client: TestClient, target: str) -> None:
    assert client.get(URL.format("docs"), params={"target_recall": target}).status_code == 422


def test_the_advice_folder_is_not_a_dataset(client: TestClient) -> None:
    names = [d["name"] for d in client.get("/api/playground/datasets").json()]

    assert sorted(names) == ["changed", "docs", "fresh"]
