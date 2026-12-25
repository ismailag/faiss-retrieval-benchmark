"""The live test through the API: a search on the real source of a copy, only for the own page."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tiny_model
from fake_model import serve_model
from fake_qdrant import serve_qdrant
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from vecbench.api import create_app
from vecbench.databases import import_qdrant
from vecbench.playground import StoredPlayground, stored_view
from vecbench.question_model import QuestionModel, check_model
from vecbench.store import Source, StoredEmbedding, write_dataset

KEY = "s3cret-key"
WORDS = tiny_model.WORDS[3:]
TEXTS = [f"{a} {b} {c}" for i, a in enumerate(WORDS) for b in WORDS[i:] for c in WORDS]
VIEW: dict[str, Any] = {"dim": 2, "seed": 3, "n_points": 1_000}
URL = "/api/playground/stored/docs/live-search"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def app(tmp_path: Path, data_dir: Path) -> FastAPI:
    return create_app(results_dir=tmp_path / "results", data_dir=data_dir, local=True)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def qdrant() -> QdrantClient:
    """Texts with the vectors of the tiny model."""
    vectors = [tiny_model.expected_vector(text) for text in TEXTS]
    client = QdrantClient(":memory:")
    params = models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
    client.create_collection("docs", vectors_config=params)
    client.upsert(
        "docs",
        points=[
            models.PointStruct(id=i, vector=v.tolist(), payload={"body": TEXTS[i]})
            for i, v in enumerate(vectors)
        ],
    )
    return client


def _copy(url: str, data_dir: Path) -> None:
    import_qdrant(
        url=url,
        collection="docs",
        vector_name=None,
        text_field="body",
        root=data_dir,
        name="docs",
    )


def _host(url: str) -> str:
    return url.removeprefix("http://")


def _live(client: TestClient, **changes: Any) -> Any:
    body = {"dataset": VIEW, "query": [0.0, 0.0], "k": 5, **changes}
    return client.post(URL, json={k: v for k, v in body.items() if v is not None})


def test_a_spot_of_the_map_is_searched_in_the_source(
    client: TestClient, data_dir: Path, qdrant: QdrantClient
) -> None:
    with serve_qdrant(qdrant, indexed=len(TEXTS)) as url:
        _copy(url, data_dir)
        spec = StoredPlayground(root=data_dir, name="docs", seed=3, n_points=1_000, dim=2)
        spot = stored_view(spec).points[0].tolist()
        copy = {"m": 16, "ef_construction": 100, "ef_search": 64}
        on_copy = client.post(
            "/api/playground/stored/docs/search",
            json={"dataset": VIEW, "query": spot, "k": 5, "hnsw": copy},
        ).json()
        live = _live(client, query=spot)

    assert live.status_code == 200, live.text
    body = live.json()
    # Nothing changed since the copy, so both exact searches agree.
    assert [t["score"] for t in body["exact"]] == pytest.approx(on_copy["exact"]["scores"])
    assert [t["rank"] for t in body["exact"]] == [1, 2, 3, 4, 5]
    assert not any(t["lost"] for t in body["exact"])
    assert (body["k"], body["instead"]) == (5, [])
    assert (body["n_points"], body["n_indexed"]) == (len(TEXTS), len(TEXTS))


def test_a_question_shows_what_the_source_lost(
    client: TestClient, data_dir: Path, qdrant: QdrantClient
) -> None:
    question = "ship war tree"
    wanted = tiny_model.expected_vector(question)
    scores = np.array([wanted @ tiny_model.expected_vector(text) for text in TEXTS])
    # Texts with the same words have the same vector: lose every one of the best.
    best = [i for i, score in enumerate(scores) if score > scores.max() - 1e-6]
    searches: list[dict[str, Any]] = []
    with serve_qdrant(qdrant, loses=best, searches=searches) as url, serve_model() as model:
        _copy(url, data_dir)
        web = QuestionModel(name="tiny", url=model.url)
        check_model(data_dir, "docs", web)
        checked = len(model.texts)
        response = _live(client, query=None, question=question, hnsw_ef=77)

    assert response.status_code == 200, response.text
    exact, instead = response.json()["exact"], response.json()["instead"]
    lost = [t for t in exact if t["lost"]]
    assert {t["text"] for t in lost} == {TEXTS[i] for i in best}
    assert all(sorted(t["text"].split()) == ["ship", "tree", "war"] for t in lost)
    assert len(instead) == len(lost)
    assert not {t["text"] for t in instead} & {t["text"] for t in exact}
    assert model.texts[checked:] == [question]
    assert searches[0]["params"] == {"hnsw_ef": 77}


def test_a_question_is_tested_without_a_map(
    client: TestClient, data_dir: Path, qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_map(*_: Any) -> None:
        raise AssertionError("the map was drawn")

    monkeypatch.setattr("vecbench.playground._stored_map", no_map)
    with serve_qdrant(qdrant) as url, serve_model() as model:
        _copy(url, data_dir)
        check_model(data_dir, "docs", QuestionModel(name="tiny", url=model.url))
        response = _live(client, dataset=None, query=None, question="ship war tree")

    assert response.status_code == 200, response.text
    assert len(response.json()["exact"]) == 5


def test_live_search_reports_a_refused_key_without_the_key(
    app: FastAPI, client: TestClient, data_dir: Path, qdrant: QdrantClient
) -> None:
    with serve_qdrant(qdrant) as url:
        _copy(url, data_dir)
    port = int(url.rpartition(":")[2])
    with serve_qdrant(qdrant, api_key=KEY, port=port):
        refused = _live(client)
        wrong = client.put("/api/datasets/docs/source-key", json={"api_key": f"{KEY}-wrong"})
        refused_again = _live(client)
        given = client.put("/api/datasets/docs/source-key", json={"api_key": KEY})
        answered = _live(client)

    assert (refused.status_code, refused_again.status_code) == (502, 502)
    assert "needs an API key" in refused.json()["detail"]
    assert (wrong.status_code, given.status_code) == (204, 204)
    assert answered.status_code == 200, answered.text
    assert KEY not in refused_again.text + answered.text
    files = [p for p in data_dir.rglob("*") if p.is_file()]
    assert files
    assert not [p for p in files if KEY.encode() in p.read_bytes()]


def test_a_source_that_does_not_answer_is_a_clear_message(
    client: TestClient, data_dir: Path, qdrant: QdrantClient
) -> None:
    with serve_qdrant(qdrant) as url:
        _copy(url, data_dir)

    response = _live(client)

    assert response.status_code == 502
    assert f"cannot read {url}/collections/docs" in response.json()["detail"]


def test_foreign_origin_cannot_search_the_source(
    client: TestClient, tmp_path: Path, data_dir: Path, qdrant: QdrantClient
) -> None:
    searches: list[dict[str, Any]] = []
    body = {"dataset": VIEW, "query": [0.0, 0.0], "k": 5}
    on_a_network = TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))
    with serve_qdrant(qdrant, searches=searches) as url:
        _copy(url, data_dir)
        foreign = client.post(URL, json=body, headers={"origin": "https://evil.example"})
        key = client.put(
            "/api/datasets/docs/source-key",
            json={"api_key": KEY},
            headers={"origin": "https://evil.example"},
        )
        remote = on_a_network.post(URL, json=body)

    assert [r.status_code for r in (foreign, key, remote)] == [403, 403, 403]
    assert searches == []


def test_the_list_names_the_host_only_on_this_computer(
    client: TestClient, tmp_path: Path, data_dir: Path, qdrant: QdrantClient
) -> None:
    with serve_qdrant(qdrant) as url:
        _copy(url, data_dir)
    vectors = np.random.default_rng(0).normal(size=(30, 4))
    file = Source(kind="file", origin="x.npy", public=False)
    write_dataset(data_dir, "file", vectors[:20], vectors[20:], source=file)
    on_a_network = TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))

    no_key = client.put("/api/datasets/file/source-key", json={"api_key": KEY})
    here = client.get("/api/playground/datasets").json()
    there = on_a_network.get("/api/playground/datasets")

    assert {d["name"]: d["live"] for d in here} == {
        "docs": {"host": _host(url), "problem": None},
        "file": None,
    }
    assert no_key.status_code == 404
    assert [d["live"] for d in there.json()] == [None, None]
    assert _host(url) not in there.text


def test_new_vectors_have_no_live_test(client: TestClient, data_dir: Path) -> None:
    vectors = np.random.default_rng(0).normal(size=(30, 4))
    source = Source(kind="qdrant", origin="http://h:6333/collections/docs", public=False)
    made_here = StoredEmbedding(model="m", sha256="0" * 64, truncated=0)
    write_dataset(data_dir, "docs", vectors[:20], vectors[20:], source=source, embedding=made_here)

    (listed,) = client.get("/api/playground/datasets").json()
    response = _live(client)

    assert listed["live"]["host"] == "h:6333"
    assert "made on this computer" in listed["live"]["problem"]
    assert response.status_code == 422
    assert "made on this computer" in response.json()["detail"]


@pytest.mark.parametrize("changes", [{"k": 0}, {"k": 51}, {"hnsw_ef": 0}, {"question": "x"}])
def test_an_invalid_live_search_is_refused(client: TestClient, changes: dict[str, Any]) -> None:
    assert _live(client, **changes).status_code == 422


def test_a_missing_dataset_has_no_source(client: TestClient) -> None:
    responses = [_live(client), client.put("/api/datasets/docs/source-key", json={"api_key": KEY})]

    assert [r.status_code for r in responses] == [404, 404]
    assert all("no stored dataset 'docs'" in r.json()["detail"] for r in responses)


def test_the_key_of_the_import_also_opens_the_source_for_the_live_test(
    app: FastAPI, client: TestClient, qdrant: QdrantClient
) -> None:
    with serve_qdrant(qdrant, api_key=KEY) as url:
        body = {"kind": "import_qdrant", "name": "docs", "url": url, "collection": "docs"}
        job = client.post("/api/jobs", json={**body, "text_field": "body", "api_key": KEY}).json()
        app.state.jobs._runs[job["id"]].watcher.join()
        assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "succeeded"
        answered = _live(client)

    assert answered.status_code == 200, answered.text
