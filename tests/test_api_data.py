"""The API routes that change the data folder: look at a source, run a job, stop it."""

import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_qdrant import serve_qdrant
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from vecbench import retrieval
from vecbench.api import create_app
from vecbench.databases import S3VectorsIndex
from vecbench.datasets import make_dataset
from vecbench.jobs import JobRunner
from vecbench.sources import SourceError
from vecbench.store import Source, read_passages, write_dataset

KEY = "s3cret-key"
WAIT_S = 90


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


def in_memory(n: int = 60) -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        "docs", vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT)
    )
    rows = np.random.default_rng(3).standard_normal((n, 4))
    qdrant.upsert(
        "docs",
        points=[
            models.PointStruct(id=i, vector=[float(v) for v in row], payload={"body": f"text {i}"})
            for i, row in enumerate(rows)
        ],
    )
    return qdrant


def finished(client: TestClient, job: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + WAIT_S
    while True:
        now: dict[str, Any] = client.get(f"/api/jobs/{job['id']}").json()
        if now["status"] != "running":
            return now
        assert time.monotonic() < deadline, now["message"]
        time.sleep(0.05)


def import_docs(url: str, **changes: Any) -> dict[str, Any]:
    job = {"kind": "import_qdrant", "name": "mine", "url": url, "collection": "docs"}
    return {**job, **changes}


def test_a_user_can_look_at_a_qdrant_server_and_import_a_collection(
    client: TestClient, data_dir: Path
) -> None:
    with serve_qdrant(in_memory(), api_key=KEY) as url:
        look = {"url": url, "api_key": KEY}
        listed = client.post("/api/sources/qdrant/inspect", json=look)
        described = client.post("/api/sources/qdrant/inspect", json={**look, "collection": "docs"})
        body = import_docs(url, text_field="body", api_key=KEY)
        started = client.post("/api/jobs", json=body)
        done = finished(client, started.json())

    assert listed.json() == {"collections": ["docs"], "collection": None}
    assert described.json() == {
        "collections": None,
        "collection": {
            "name": "docs",
            "n_points": 60,
            "vectors": [
                {
                    "name": None,
                    "dim": 4,
                    "distance": "Dot",
                    "hnsw": {"m": 16, "ef_construction": 100},
                }
            ],
            "text_fields": ["body"],
        },
    }
    assert started.status_code == 202
    assert (started.json()["kind"], started.json()["dataset"]) == ("import", "mine")
    assert done["status"] == "succeeded", done["message"]
    assert "imported mine: 48 base vectors, 12 queries" in done["message"]
    assert [d["name"] for d in client.get("/api/playground/datasets").json()] == ["mine"]
    passages = read_passages(data_dir, "mine", [0])
    assert passages is not None
    assert passages[0].text == f"text {passages[0].id}"
    # The key is in no answer and in no file.
    answers = [listed.text, described.text, started.text, str(done)]
    files = [f.read_bytes() for f in data_dir.rglob("*") if f.is_file()]
    assert not any(KEY in text for text in answers)
    assert not any(KEY.encode() in data for data in files)


def test_inspect_reports_a_refused_key_without_the_key(client: TestClient) -> None:
    with serve_qdrant(in_memory(), api_key="another") as url:
        look = client.post("/api/sources/qdrant/inspect", json={"url": url, "api_key": KEY})
        job = client.post("/api/jobs", json=import_docs(url, api_key=KEY)).json()
        done = finished(client, job)

    assert look.status_code == 502
    assert "refused the request (401)" in look.json()["detail"]
    assert done["status"] == "failed"
    assert "refused the request (401)" in done["message"]
    assert KEY not in look.text + str(done)


def test_a_server_that_does_not_answer_is_a_clear_message(client: TestClient) -> None:
    look = client.post("/api/sources/qdrant/inspect", json={"url": "http://127.0.0.1:1"})

    assert look.status_code == 502
    assert "cannot read http://127.0.0.1:1" in look.json()["detail"]


def test_a_running_import_can_be_stopped(client: TestClient, data_dir: Path) -> None:
    with serve_qdrant(in_memory(), held=threading.Event()) as url:
        job = client.post("/api/jobs", json=import_docs(url)).json()
        busy = client.post("/api/jobs", json=import_docs(url, name="second"))
        stopped = client.delete(f"/api/jobs/{job['id']}")

    assert busy.status_code == 409
    assert "'mine' is running" in busy.json()["detail"]
    assert stopped.json()["status"] == "cancelled"
    assert not data_dir.exists() or list(data_dir.iterdir()) == []


def test_a_job_that_cannot_work_does_not_start(client: TestClient, data_dir: Path) -> None:
    vectors = make_dataset(n_base=60, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    source = Source(kind="file", origin="x.npy", public=False)
    write_dataset(data_dir, "mine", vectors.base, vectors.queries, source=source)
    url = "http://127.0.0.1:1"

    taken = client.post("/api/jobs", json=import_docs(url))
    absent = client.post("/api/jobs", json={"kind": "advise", "dataset": "absent"})
    path = client.post("/api/jobs", json=import_docs(url, name="../mine"))
    secret = client.post("/api/jobs", json=import_docs(f"http://user:{KEY}@h:1", name="other"))
    unknown = client.post("/api/jobs", json={"kind": "bench", "dataset": "mine"})

    assert (taken.status_code, absent.status_code) == (409, 404)
    assert "already exists" in taken.json()["detail"]
    assert [r.status_code for r in (path, secret, unknown)] == [422, 422, 422]
    assert KEY not in secret.text


def test_advice_runs_as_a_job(client: TestClient, data_dir: Path) -> None:
    vectors = make_dataset(n_base=300, n_queries=20, dim=8, n_clusters=4, spread=0.5, seed=0)
    source = Source(kind="file", origin="x.npy", public=False)
    write_dataset(data_dir, "mine", vectors.base, vectors.queries, source=source)
    assert client.get("/api/playground/stored/mine/advice").status_code == 404

    job = client.post("/api/jobs", json={"kind": "advise", "dataset": "mine"}).json()
    done = finished(client, job)

    assert (done["kind"], done["dataset"]) == ("advice", "mine")
    assert done["status"] == "succeeded", done["message"]
    assert client.get("/api/playground/stored/mine/advice").json()["n_base"] == 300


def test_a_reloaded_page_finds_the_jobs(app: FastAPI, client: TestClient) -> None:
    assert client.get("/api/jobs").json() == []
    jobs = JobRunner(
        command=[sys.executable, "-c", "import sys, time; time.sleep(int(sys.argv[1]))"]
    )
    app.state.jobs = jobs
    first = jobs.start(kind="import", dataset="one", args=["0"])
    jobs._runs[first.id].watcher.join()
    jobs.start(kind="advice", dataset="two", args=["600"])

    listed = client.get("/api/jobs").json()

    assert [(j["dataset"], j["status"]) for j in listed] == [
        ("one", "succeeded"),
        ("two", "running"),
    ]


def test_an_unknown_job_is_not_found(client: TestClient) -> None:
    assert client.get("/api/jobs/absent").status_code == 404
    assert client.delete("/api/jobs/absent").status_code == 404


def test_a_value_that_looks_like_an_option_stays_a_value(
    client: TestClient, data_dir: Path
) -> None:
    with serve_qdrant(in_memory()) as url:
        body = import_docs(url, collection="--data-dir=/elsewhere")
        done = finished(client, client.post("/api/jobs", json=body).json())

    assert done["status"] == "failed"
    assert "collections/--data-dir=/elsewhere" in done["message"]


def test_s3vectors_look_up_goes_from_buckets_to_one_index(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def answer(result: Any) -> Any:
        def call(**kwargs: Any) -> Any:
            calls.append(kwargs)
            return result

        return call

    index = S3VectorsIndex(name="i", dim=8, distance="cosine", text_keys=["chunk"])
    monkeypatch.setattr("vecbench.data_api.list_s3vectors_buckets", answer(["b"]))
    monkeypatch.setattr("vecbench.data_api.list_s3vectors_indexes", answer(["i"]))
    monkeypatch.setattr("vecbench.data_api.describe_s3vectors_index", answer(index))
    where = {"region": "eu-west-1", "profile": "team"}

    def look(**more: str) -> Any:
        return client.post("/api/sources/s3vectors/inspect", json={**where, **more})

    empty = {"buckets": None, "indexes": None, "index": None}
    assert look().json() == {**empty, "buckets": ["b"]}
    assert look(bucket="b").json() == {**empty, "indexes": ["i"]}
    assert look(bucket="b", index="i").json() == {
        **empty,
        "index": {"name": "i", "dim": 8, "distance": "cosine", "text_keys": ["chunk"]},
    }
    assert look(index="i").status_code == 422
    assert calls == [where, {**where, "bucket": "b"}, {**where, "bucket": "b", "index": "i"}]


def test_s3vectors_look_up_reports_missing_credentials(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(**_: Any) -> None:
        raise SourceError("no AWS credentials found")

    monkeypatch.setattr("vecbench.data_api.list_s3vectors_buckets", refuse)

    response = client.post("/api/sources/s3vectors/inspect", json={})

    assert (response.status_code, response.json()["detail"]) == (502, "no AWS credentials found")


def test_an_s3vectors_import_passes_every_choice_to_the_command(
    app: FastAPI, client: TestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: dict[str, Any] = {}
    runner: JobRunner = app.state.jobs
    real = runner.start

    def start(**kwargs: Any) -> Any:
        started.update(kwargs)
        return real(**{**kwargs, "args": ["--help"]})

    monkeypatch.setattr(runner, "start", start)
    body = {
        "kind": "import_s3vectors",
        "name": "mine",
        "bucket": "b",
        "index": "i",
        "region": "eu-west-1",
        "profile": "team",
        "text_key": "chunk",
    }

    assert client.post("/api/jobs", json=body).status_code == 202

    assert started["args"] == [
        *("data", "import", "s3vectors", "--name=mine", f"--data-dir={data_dir}"),
        *("--bucket=b", "--index=i", "--region=eu-west-1", "--profile=team", "--text-key=chunk"),
    ]


# --- who may use these routes ----------------------------------------------------------------

WRITES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("POST", "/api/sources/qdrant/inspect", {"url": "http://127.0.0.1:1"}),
    ("POST", "/api/sources/s3vectors/inspect", {}),
    ("POST", "/api/jobs", {"kind": "advise", "dataset": "mine"}),
    ("POST", "/api/jobs", {"kind": "check_model", "dataset": "mine"}),
    ("POST", "/api/jobs", {"kind": "embed", "source": "mine", "name": "new"}),
    ("GET", "/api/jobs", None),
    ("GET", "/api/jobs/x", None),
    ("PUT", "/api/datasets/mine/model-key", {"api_key": "k"}),
    ("DELETE", "/api/jobs/x", None),
    ("DELETE", "/api/datasets/mine", None),
]


@pytest.mark.parametrize(("method", "path", "body"), WRITES)
@pytest.mark.parametrize(
    "headers",
    [
        {"origin": "https://evil.example"},
        {"origin": "http://testserver:9999"},
        {"origin": "null"},
        {"sec-fetch-site": "cross-site"},
        {"sec-fetch-site": "same-site"},
    ],
)
def test_foreign_origin_cannot_start_a_job(
    client: TestClient, method: str, path: str, body: Any, headers: dict[str, str]
) -> None:
    response = client.request(method, path, json=body, headers=headers)

    assert response.status_code == 403
    assert "own page" in response.json()["detail"]


def test_the_own_page_may_start_a_job(client: TestClient) -> None:
    headers = {"origin": "http://testserver", "sec-fetch-site": "same-origin"}

    response = client.post("/api/jobs", json={"kind": "advise", "dataset": "a"}, headers=headers)

    assert response.status_code == 404  # allowed, but no such dataset


@pytest.mark.parametrize(("method", "path", "body"), WRITES)
def test_a_server_open_to_the_network_starts_no_job(
    tmp_path: Path, method: str, path: str, body: Any
) -> None:
    app = create_app(results_dir=tmp_path / "results", data_dir=tmp_path / "data")

    response = TestClient(app).request(method, path, json=body)

    assert response.status_code == 403
    assert "only when the server listens on this computer" in response.json()["detail"]


def test_the_running_job_ends_with_the_server(app: FastAPI) -> None:
    with serve_qdrant(in_memory(), held=threading.Event()) as url:
        with TestClient(app) as client:
            job = client.post("/api/jobs", json=import_docs(url)).json()

        assert app.state.jobs.get(job["id"]).status == "cancelled"


# --- remove a dataset ------------------------------------------------------------------------


def write(data_dir: Path, name: str) -> None:
    vectors = make_dataset(n_base=150, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    source = Source(kind="file", origin="x.npy", public=False)
    write_dataset(data_dir, name, vectors.base, vectors.queries, source=source)


def test_a_removed_dataset_leaves_nothing_behind(client: TestClient, data_dir: Path) -> None:
    write(data_dir, "mine")
    write(data_dir, "other")
    advice = data_dir / ".advice" / "mine.json"
    advice.parent.mkdir()
    advice.write_text("{}")
    (data_dir / ".advice" / "other.json").write_text("{}")
    opened = retrieval.open_dataset(data_dir, "mine")

    response = client.delete("/api/datasets/mine")

    assert (response.status_code, response.content) == (204, b"")
    left = sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*") if p.is_file())
    assert left == [
        *(".advice/other.json", "other/base.npy", "other/manifest.json", "other/queries.npy"),
    ]
    assert [d["name"] for d in client.get("/api/playground/datasets").json()] == ["other"]
    assert client.delete("/api/datasets/mine").status_code == 404
    # Its vectors are not kept in memory either.
    assert opened is not None
    assert retrieval._open is None


def test_removing_a_dataset_keeps_another_one_in_memory(client: TestClient, data_dir: Path) -> None:
    write(data_dir, "mine")
    write(data_dir, "other")
    opened = retrieval.open_dataset(data_dir, "other")

    assert client.delete("/api/datasets/mine").status_code == 204

    assert retrieval.open_dataset(data_dir, "other") is opened


def test_a_dataset_that_a_job_works_on_cannot_be_removed(
    app: FastAPI, client: TestClient, data_dir: Path
) -> None:
    write(data_dir, "mine")
    write(data_dir, "other")
    jobs = JobRunner(command=[sys.executable, "-c", "import time; time.sleep(600)"])
    app.state.jobs = jobs
    jobs.start(kind="advice", dataset="mine", args=[])

    busy = client.delete("/api/datasets/mine")
    free = client.delete("/api/datasets/other")

    assert (busy.status_code, free.status_code) == (409, 204)
    assert (data_dir / "mine" / "manifest.json").is_file()


@pytest.mark.parametrize("name", [".advice", "..", "%2e%2e", "not-a-dataset"])
def test_only_a_stored_dataset_can_be_removed(
    client: TestClient, data_dir: Path, name: str
) -> None:
    write(data_dir, "mine")
    (data_dir / "not-a-dataset").mkdir()
    (data_dir / "not-a-dataset" / "keep.txt").write_text("keep")
    (data_dir / ".advice").mkdir()

    assert client.delete(f"/api/datasets/{name}").status_code in (404, 405, 422)

    assert (data_dir / "not-a-dataset" / "keep.txt").is_file()
    assert (data_dir / ".advice").is_dir()
    assert (data_dir / "mine" / "manifest.json").is_file()
