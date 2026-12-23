"""The playground API with the user's own question model: check it, ask with it, forget it."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tiny_model
from fake_model import FakeModel, serve_model
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vecbench import question_model
from vecbench.api import create_app
from vecbench.jobs import JobRunner
from vecbench.store import Passage, Source, SourceText, write_dataset

KEY = "s3cret-key"
WAIT_S = 90
PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
WORDS = tiny_model.WORDS[3:]
TEXTS = [f"{a} {b} {c}" for i, a in enumerate(WORDS) for b in WORDS[i:] for c in WORDS]
VIEW = {"dim": 2, "seed": 3, "n_points": 1_000}
SEARCH: dict[str, Any] = {
    "dataset": VIEW,
    "k": 5,
    "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 64},
}
URL = "/api/playground/stored/docs/search"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """ "docs": a collection from a database, with text. Which model made it is not known."""
    root = tmp_path / "data"
    vectors = np.array([tiny_model.expected_vector(text) for text in TEXTS])
    passages = [Passage(i, text) for i, text in enumerate(TEXTS)]
    write_dataset(
        root,
        "docs",
        vectors[:-2],
        vectors[-2:],
        source=PRIVATE,
        query_split="held_out",
        split_seed=0,
        text=SourceText(field="body", base=passages[:-2], queries=passages[-2:]),
    )
    return root


@pytest.fixture
def app(tmp_path: Path, data_dir: Path) -> FastAPI:
    return create_app(results_dir=tmp_path / "results", data_dir=data_dir, local=True)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client


def check(client: TestClient, model: FakeModel, **changes: Any) -> dict[str, Any]:
    """Run the check as the web app does, and wait for its end."""
    body = {"kind": "check_model", "dataset": "docs", "url": model.url, "model": "tiny", **changes}
    started = client.post("/api/jobs", json=body)
    assert started.status_code == 202, started.text
    deadline = time.monotonic() + WAIT_S
    while True:
        job: dict[str, Any] = client.get(f"/api/jobs/{started.json()['id']}").json()
        if job["status"] != "running":
            return job
        assert time.monotonic() < deadline, job["message"]
        time.sleep(0.05)


def ask(client: TestClient, question: str, **headers: str) -> Any:
    return client.post(URL, json={**SEARCH, "question": question}, headers=headers)


def listed(client: TestClient) -> Any:
    return client.get("/api/playground/datasets").json()[0]["question_model"]


def test_a_user_checks_their_model_and_asks_with_it(client: TestClient, data_dir: Path) -> None:
    refused = ask(client, "ship war tree")
    assert refused.status_code == 422
    assert "vecbench model check --dataset docs" in refused.json()["detail"]
    assert listed(client) is None

    with serve_model(api_key=KEY) as model:
        done = check(client, model, api_key=KEY, question_prefix="river ")
        checked = len(model.texts)
        answer = ask(client, "ship war")

    assert done["status"] == "succeeded", done["message"]
    assert (done["kind"], done["dataset"]) == ("model_check", "docs")
    host = model.url.removeprefix("http://").removesuffix("/v1")
    assert listed(client) == {"name": "tiny", "host": host}
    # The question goes to the model with its prefix, and its vector is searched.
    assert model.texts[checked:] == ["river ship war"]
    assert model.keys[-1] == f"Bearer {KEY}"
    body = answer.json()
    assert sorted(TEXTS[body["exact"]["ids"][0]].split()) == ["river", "ship", "war"]
    assert body["exact"]["scores"][0] == pytest.approx(1.0, abs=1e-6)
    assert body["embed_ms"] > 0
    # The key is in no file and in no answer.
    assert KEY not in done["message"] + answer.text
    files = [p for p in data_dir.rglob("*") if p.is_file()]
    assert files
    assert not [p for p in files if KEY.encode() in p.read_bytes()]


def test_a_refused_key_is_the_message_of_the_job_and_never_shown(client: TestClient) -> None:
    with serve_model(api_key="another") as model:
        done = check(client, model, api_key=KEY)

    assert done["status"] == "failed"
    assert "refused the request (401)" in done["message"]
    assert KEY not in done["message"]
    assert listed(client) is None


def test_model_timeout_is_a_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    with serve_model() as model:
        assert check(client, model)["status"] == "succeeded"
    port = int(model.url.split(":")[2].split("/")[0])
    monkeypatch.setattr(question_model, "REQUEST_TIMEOUT_S", 0.2)

    with serve_model(held=threading.Event(), port=port):
        silent = ask(client, "ship war")
    down = ask(client, "ship war")
    spot = client.post(URL, json={**SEARCH, "query": [1.0, 2.0]})

    assert silent.status_code == 503
    assert "did not answer within" in silent.json()["detail"]
    assert down.status_code == 503
    assert "cannot reach" in down.json()["detail"]
    # The map can still be searched without the model.
    assert spot.status_code == 200


def test_a_model_that_changed_its_dimension_is_a_503(client: TestClient) -> None:
    with serve_model() as model:
        assert check(client, model)["status"] == "succeeded"
    port = int(model.url.split(":")[2].split("/")[0])

    with serve_model(lambda _: [1.0, 2.0], port=port):
        response = ask(client, "ship war")

    assert response.status_code == 503
    assert "check the model again" in response.json()["detail"]


@pytest.mark.parametrize(
    "headers", [{"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}]
)
def test_another_website_cannot_send_a_question_to_the_model(
    client: TestClient, headers: dict[str, str]
) -> None:
    with serve_model() as model:
        assert check(client, model)["status"] == "succeeded"
        sent = len(model.texts)
        response = ask(client, "ship war", **headers)

    assert response.status_code == 403
    assert len(model.texts) == sent


def test_a_server_open_to_the_network_sends_no_question(
    client: TestClient, tmp_path: Path, data_dir: Path
) -> None:
    """Others could spend the user's key, and the list would name a private host."""
    with serve_model() as model:
        assert check(client, model)["status"] == "succeeded"
        sent = len(model.texts)
        with TestClient(create_app(results_dir=tmp_path / "r", data_dir=data_dir)) as network:
            response = ask(network, "ship war")
            shown = listed(network)

    assert response.status_code == 403
    assert len(model.texts) == sent
    assert shown is None


def test_a_key_can_be_given_again_after_a_restart(
    client: TestClient, tmp_path: Path, data_dir: Path
) -> None:
    key = "/api/datasets/docs/model-key"
    assert client.put(key, json={"api_key": KEY}).status_code == 404  # no model yet

    with serve_model(api_key=KEY) as model:
        assert check(client, model, api_key=KEY)["status"] == "succeeded"
        restarted = create_app(results_dir=tmp_path / "r", data_dir=data_dir, local=True)
        with TestClient(restarted) as again:
            forgotten = ask(again, "ship war")
            given = again.put(key, json={"api_key": KEY})
            answered = ask(again, "ship war")

    assert forgotten.status_code == 503
    assert "needs an API key" in forgotten.json()["detail"]
    assert (given.status_code, given.content) == (204, b"")
    assert answered.status_code == 200
    assert client.put("/api/datasets/absent/model-key", json={"api_key": KEY}).status_code == 404


def test_removing_a_dataset_forgets_its_question_model(client: TestClient, data_dir: Path) -> None:
    with serve_model() as model:
        assert check(client, model)["status"] == "succeeded"

    assert client.delete("/api/datasets/docs").status_code == 204

    assert [p for p in data_dir.rglob("*") if p.is_file()] == []


# --- what a request may say ------------------------------------------------------------------


@pytest.fixture
def started(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What each job was started with. The command itself does nothing."""
    calls: list[dict[str, Any]] = []
    runner: JobRunner = app.state.jobs
    real = runner.start

    def start(**kwargs: Any) -> Any:
        calls.append(kwargs)
        job = real(**{**kwargs, "args": ["--help"]})
        runner._runs[job.id].watcher.join()
        return job

    monkeypatch.setattr(runner, "start", start)
    return calls


def test_a_check_passes_every_choice_to_the_command(
    client: TestClient, data_dir: Path, started: list[dict[str, Any]]
) -> None:
    body = {
        "kind": "check_model",
        "dataset": "docs",
        "url": "http://host:1/v1/embeddings",
        "model": "tiny",
        "api_key": KEY,
        "text_prefix": "passage: ",
        "question_prefix": "--query: ",
    }

    assert client.post("/api/jobs", json=body).status_code == 202

    assert started[0]["args"] == [
        *("model", "check", "--dataset=docs", f"--data-dir={data_dir}", "--url=http://host:1/v1"),
        *("--model=tiny", "--text-prefix=passage: ", "--question-prefix=--query: "),
    ]
    assert started[0]["secrets"] == {"QUESTION_MODEL_API_KEY": KEY}


def test_a_key_is_remembered_for_its_own_address_only(
    client: TestClient, started: list[dict[str, Any]]
) -> None:
    body = {"kind": "check_model", "dataset": "docs", "model": "tiny"}

    client.post("/api/jobs", json={**body, "url": "http://host:1/v1", "api_key": KEY})
    client.post("/api/jobs", json={**body, "url": "http://host:1/v1/"})
    client.post("/api/jobs", json={**body, "url": "http://other:1/v1"})
    client.post("/api/jobs", json={"kind": "check_model", "dataset": "docs"})

    key = {"QUESTION_MODEL_API_KEY": KEY}
    assert [call["secrets"] for call in started] == [key, key, {}, {}]


def test_new_vectors_are_made_by_the_command(
    client: TestClient, data_dir: Path, started: list[dict[str, Any]]
) -> None:
    body = {"kind": "embed", "source": "docs", "name": "docs-bge"}

    job = client.post("/api/jobs", json=body)

    assert (job.json()["kind"], job.json()["dataset"]) == ("embedding", "docs-bge")
    assert started[0]["args"] == [
        *("data", "embed", "--from=docs", "--name=docs-bge", f"--data-dir={data_dir}"),
    ]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"kind": "check_model", "dataset": "absent"}, 404),
        ({"kind": "check_model", "dataset": "docs", "url": "http://host/v1"}, 422),
        ({"kind": "check_model", "dataset": "docs", "model": "tiny"}, 422),
        ({"kind": "check_model", "dataset": "docs", "api_key": KEY}, 422),
        (
            {
                "kind": "check_model",
                "dataset": "docs",
                "url": f"http://host/v1?key={KEY}",
                "model": "tiny",
            },
            422,
        ),
        ({"kind": "embed", "source": "absent", "name": "new"}, 404),
        ({"kind": "embed", "source": "docs", "name": "docs"}, 409),
    ],
)
def test_a_job_that_cannot_work_does_not_start(
    client: TestClient, started: list[dict[str, Any]], body: dict[str, Any], status: int
) -> None:
    response = client.post("/api/jobs", json=body)

    assert response.status_code == status
    assert KEY not in response.text
    assert started == []
