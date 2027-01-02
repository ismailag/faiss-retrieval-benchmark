"""The relevance of found chunks through the API: optional, with the user's own account, and only
for the own page."""

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_reranker import ACCOUNT_ID, TOKEN, FakeReranker, serve_reranker, use
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vecbench import relevance
from vecbench.api import create_app
from vecbench.store import Passage, Source, SourceText, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
TEXTS = [
    *("reset the password", "the password of the printer", "pay the bill", None, "  "),
    *("reset the printer", "a new bill", "the password", "reset it", "open the door"),
]
"""Eight rows and two held-out ones. Two rows have no words."""
QUESTION = "reset the password"
STATUS = "/api/relevance"
ACCOUNT = "/api/relevance/account"
RATE = "/api/playground/stored/docs/relevance"
GIVEN = {"account_id": ACCOUNT_ID, "api_token": TOKEN}


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """ "docs": a collection with text, two of its vectors held out. "bare": vectors only."""
    root = tmp_path / "data"
    vectors = np.random.default_rng(1).normal(size=(len(TEXTS), 6))
    passages = [Passage(f"id-{i}", text) for i, text in enumerate(TEXTS)]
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
    write_dataset(root, "bare", np.eye(6), np.eye(6)[:1], source=PRIVATE)
    return root


@pytest.fixture
def app(tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    return create_app(results_dir=tmp_path / "results", data_dir=data_dir, local=True)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeReranker]:
    """The stand-in in the place of Cloudflare."""
    with serve_reranker() as server:
        use(monkeypatch, server)
        yield server


def rate(client: TestClient, rows: list[int], question: str = QUESTION, **headers: str) -> Any:
    return client.post(RATE, json={"question": question, "rows": rows}, headers=headers)


def scores(response: Any) -> dict[int, float | None]:
    assert response.status_code == 200, response.text
    return {chunk["row"]: chunk["relevance"] for chunk in response.json()["chunks"]}


def test_a_user_gives_an_account_and_sees_how_relevant_each_chunk_is(
    client: TestClient, server: FakeReranker
) -> None:
    before = client.get(STATUS).json()
    given = client.put(ACCOUNT, json=GIVEN)
    after = client.get(STATUS).json()
    # The ids of both result lists, so some come twice. Row 9 is one that the import held out.
    response = rate(client, [0, 1, 2, 3, 0, 4, 9, 1])

    model = {"provider": "Cloudflare Workers AI", "model": "@cf/baai/bge-reranker-base"}
    host = server.url.removeprefix("http://").split("/")[0]
    assert before == {**model, "host": host, "ready": False}
    assert (given.status_code, given.content) == (204, b"")
    assert after == {**model, "host": host, "ready": True}
    assert [chunk["row"] for chunk in response.json()["chunks"]] == [0, 1, 2, 3, 4, 9]
    expected = {0: 1.0, 1: 2 / 3, 2: 1 / 3, 3: None, 4: None, 9: 1 / 3}
    assert scores(response) == pytest.approx(expected)
    assert response.json()["n_sent"] == 4
    # Only the question and the texts leave, in one request.
    assert [body["query"] for body in server.requests] == [QUESTION]
    assert server.texts == [TEXTS[0], TEXTS[1], TEXTS[2], TEXTS[9]]
    assert set(server.requests[0]) == {"query", "contexts", "top_k"}


def test_only_chunks_that_are_new_for_the_question_are_sent(
    client: TestClient, server: FakeReranker
) -> None:
    client.put(ACCOUNT, json=GIVEN)
    first = rate(client, [0, 1, 2])
    more = rate(client, [2, 5, 1])
    same = rate(client, [1, 2, 5])
    other = rate(client, [0], question=f"  {QUESTION} now ")

    sent = [response.json()["n_sent"] for response in (first, more, same, other)]
    assert sent == [3, 1, 0, 1]
    assert server.texts == [TEXTS[0], TEXTS[1], TEXTS[2], TEXTS[5], TEXTS[0]]
    assert scores(more) == pytest.approx({2: 1 / 3, 5: 2 / 3, 1: 2 / 3})
    # Without the spaces around it, like the question of a search.
    assert server.requests[-1]["query"] == f"{QUESTION} now"


def test_the_account_can_come_from_the_environment(
    client: TestClient, server: FakeReranker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT_ID)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", TOKEN)

    assert client.get(STATUS).json()["ready"] is True
    assert server.requests == []  # to know of an account sends nothing
    assert scores(rate(client, [0])) == {0: 1.0}


def test_without_an_account_nothing_is_sent(client: TestClient, server: FakeReranker) -> None:
    response = rate(client, [0])

    assert response.status_code == 409
    assert "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN" in response.json()["detail"]
    assert (server.requests, server.keys) == ([], [])


def test_a_search_sends_nothing_and_stays_the_same(
    client: TestClient, server: FakeReranker
) -> None:
    """The relevance has a route of its own: a search never waits for the provider."""
    body = {
        "dataset": {"dim": 2, "seed": 3, "n_points": 1_000},
        "query": [0.0, 0.0],
        "k": 5,
        "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 64},
    }
    url = "/api/playground/stored/docs/search"
    before = client.post(url, json=body).json()
    client.put(ACCOUNT, json=GIVEN)
    again = client.post(url, json=body).json()
    assert server.requests == []
    rate(client, before["exact"]["ids"])
    after = client.post(url, json=body).json()

    for answer in (before, again, after):
        del answer["timing_us"]
    assert before == again == after
    assert len(server.requests) == 1


def test_a_wrong_token_is_a_clear_message_and_a_right_one_helps(
    client: TestClient, server: FakeReranker
) -> None:
    client.put(ACCOUNT, json={**GIVEN, "api_token": "wrong-token"})
    refused = rate(client, [0])
    client.put(ACCOUNT, json=GIVEN)
    answered = rate(client, [0])

    assert refused.status_code == 502
    assert "refused the request (401)" in refused.json()["detail"]
    assert "wrong-token" not in refused.text
    assert scores(answered) == {0: 1.0}


def test_a_provider_without_an_answer_is_a_502(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.put(ACCOUNT, json=GIVEN)
    use(monkeypatch, "http://127.0.0.1:1/client/v4")
    down = rate(client, [0])
    monkeypatch.setattr(relevance, "REQUEST_TIMEOUT_S", 0.2)
    with serve_reranker(held=threading.Event()) as silent:
        use(monkeypatch, silent)
        late = rate(client, [0])
    with serve_reranker(answer=(200, b'{"result": {"response": []}}')) as odd:
        use(monkeypatch, odd)
        unusable = rate(client, [0])

    assert (down.status_code, late.status_code, unusable.status_code) == (502, 502, 502)
    assert "cannot reach" in down.json()["detail"]
    assert "did not answer within" in late.json()["detail"]
    assert "is not one usable score per text" in unusable.json()["detail"]


def test_the_secrets_and_the_question_are_in_no_file_no_log_and_no_answer(
    client: TestClient, server: FakeReranker, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    question = "whose unusual password"
    with caplog.at_level(logging.DEBUG):
        answers = [
            client.put(ACCOUNT, json=GIVEN),
            client.get(STATUS),
            rate(client, [0, 1], question=question),
            rate(client, [0, 99], question=question),
            client.put(ACCOUNT, json={"account_id": f"{ACCOUNT_ID}x", "api_token": f"{TOKEN}\n."}),
            client.put(ACCOUNT, json={**GIVEN, "more": TOKEN}),
        ]

    assert [answer.status_code for answer in answers] == [204, 200, 200, 422, 422, 422]
    assert len(server.requests) == 1
    shown = caplog.text + "".join(answer.text for answer in answers)
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert files
    for secret in (ACCOUNT_ID, TOKEN, question):
        assert secret not in shown
        assert not [path for path in files if secret.encode() in path.read_bytes()]


def test_a_new_server_has_forgotten_the_account_and_the_scores(
    client: TestClient, server: FakeReranker, tmp_path: Path, data_dir: Path
) -> None:
    client.put(ACCOUNT, json=GIVEN)
    rate(client, [0])
    restarted = create_app(results_dir=tmp_path / "r", data_dir=data_dir, local=True)

    with TestClient(restarted) as again:
        assert again.get(STATUS).json()["ready"] is False
        assert rate(again, [0]).status_code == 409
        again.put(ACCOUNT, json=GIVEN)
        assert rate(again, [0]).json()["n_sent"] == 1

    assert len(server.requests) == 2


# --- who may ask -------------------------------------------------------------------------------


def ask_all(client: TestClient, headers: dict[str, str]) -> list[int]:
    return [
        client.get(STATUS, headers=headers).status_code,
        client.put(ACCOUNT, json={**GIVEN, "api_token": "theirs"}, headers=headers).status_code,
        rate(client, [0], **headers).status_code,
    ]


@pytest.mark.parametrize(
    "headers", [{"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}]
)
def test_another_website_can_send_nothing_with_the_users_account(
    client: TestClient, server: FakeReranker, headers: dict[str, str]
) -> None:
    client.put(ACCOUNT, json=GIVEN)

    assert ask_all(client, headers) == [403, 403, 403]

    assert server.requests == []
    assert scores(rate(client, [0])) == {0: 1.0}  # their account did not replace the user's


def test_a_server_open_to_the_network_sends_nothing(
    server: FakeReranker, tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Others could spend the user's money, and send the user's texts out."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT_ID)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", TOKEN)

    with TestClient(create_app(results_dir=tmp_path / "r", data_dir=data_dir)) as network:
        assert ask_all(network, {}) == [403, 403, 403]

    assert server.requests == []


# --- what a request may say --------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"question": ""},
        {"question": " \n "},
        {"question": "secret " * 200},
        {"question": None},
        {"rows": []},
        {"rows": [-2]},
        {"rows": [10]},
        {"rows": [0] * 101},
        {"rows": ["first"]},
        {"texts": ["a text of the page"]},
    ],
    ids=[
        *("empty", "blank", "too-long", "no-question", "no-rows", "negative-row", "row-too-high"),
        *("too-many-rows", "a-word", "own-texts"),
    ],
)
def test_a_request_that_cannot_be_rated_sends_nothing(
    client: TestClient, server: FakeReranker, change: dict[str, Any]
) -> None:
    client.put(ACCOUNT, json=GIVEN)

    response = client.post(RATE, json={"question": QUESTION, "rows": [0], **change})

    assert response.status_code == 422
    assert "secret" not in response.text
    assert server.requests == []


def test_every_chunk_of_the_largest_search_can_be_rated_at_once(
    client: TestClient, server: FakeReranker
) -> None:
    """Two lists of the largest k with nothing in common have 100 chunks."""
    client.put(ACCOUNT, json=GIVEN)

    assert len(scores(rate(client, [0, 1] * 50))) == 2


def test_a_dataset_without_text_or_without_files_says_so(
    client: TestClient, server: FakeReranker, data_dir: Path
) -> None:
    client.put(ACCOUNT, json=GIVEN)
    body = {"question": QUESTION, "rows": [0]}

    bare = client.post("/api/playground/stored/bare/relevance", json=body)
    absent = client.post("/api/playground/stored/absent/relevance", json=body)
    text_file = next((data_dir / "docs").glob("*text*"))
    text_file.write_bytes(text_file.read_bytes() + b"{}\n")
    changed = client.post(RATE, json=body)

    assert (bare.status_code, absent.status_code, changed.status_code) == (422, 404, 500)
    assert "holds no text" in bare.json()["detail"]
    assert "changed after the import" in changed.json()["detail"]
    assert server.requests == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"account_id": "me@example.com"}, "a Cloudflare account ID has 32 characters"),
        ({"api_token": "  "}, "the API token is empty"),
    ],
    ids=["account", "token"],
)
def test_an_account_that_cannot_work_is_refused_in_plain_words(
    client: TestClient, change: dict[str, str], expected: str
) -> None:
    client.put(ACCOUNT, json=GIVEN)

    response = client.put(ACCOUNT, json={**GIVEN, **change})

    assert response.status_code == 422
    assert expected in response.json()["detail"]
    assert "me@example.com" not in response.text
    assert client.get(STATUS).json()["ready"] is True  # the one before still counts
