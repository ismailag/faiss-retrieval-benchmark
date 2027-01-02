"""The hosted reranker behind its web address, and the scores that are kept."""

import json
import logging
import math
import threading
import time
from dataclasses import replace
from typing import Any

import pytest
from fake_reranker import ACCOUNT_ID, TOKEN, raw_score, serve_reranker, shared_words, use

from vecbench import relevance
from vecbench.relevance import (
    BGE_RERANKER,
    CloudflareAccount,
    CloudflareReranker,
    RelevanceCache,
    RelevanceError,
    open_reranker,
)

ACCOUNT = CloudflareAccount(ACCOUNT_ID, TOKEN)
QUESTION = "how do I reset my password"
TEXTS = ["my cat", "reset my password", "how do I reset my password", "a tree"]


@pytest.fixture(autouse=True)
def nobody_calls_cloudflare(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a stand-in, a request ends on this computer, where nothing listens."""
    use(monkeypatch, "http://127.0.0.1:1/client/v4")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)


def answer(*scores: tuple[Any, Any]) -> tuple[int, bytes]:
    """An answer of the service with these ids and scores."""
    items = [{"id": i, "score": score} for i, score in scores]
    return 200, json.dumps({"result": {"response": items}, "success": True}).encode()


# --- what goes to Cloudflare, and what comes back ----------------------------------------------


def test_the_model_is_the_one_that_the_page_names() -> None:
    assert BGE_RERANKER.host == "api.cloudflare.com"
    assert BGE_RERANKER.api_url.startswith("https://")
    assert BGE_RERANKER.name == "@cf/baai/bge-reranker-base"


def test_each_text_gets_its_own_score_in_the_order_of_the_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The service sends the best score first, and without top_k only the first ones."""
    with serve_reranker() as server:
        use(monkeypatch, server)
        scores = CloudflareReranker(ACCOUNT).rate(QUESTION, [*TEXTS, *TEXTS])

    assert scores == pytest.approx([1 / 6, 3 / 6, 1.0, 0.0] * 2)
    assert server.keys == [f"Bearer {TOKEN}"]
    assert "urllib" not in server.agents[0].lower()  # some firewalls refuse that name
    assert server.requests[0]["query"] == QUESTION
    assert server.texts == [*TEXTS, *TEXTS]


@pytest.mark.parametrize("texts", [TEXTS, ["reset my password"], ["my password how do I"]])
def test_raw_scores_become_numbers_from_0_to_1(
    monkeypatch: pytest.MonkeyPatch, texts: list[str]
) -> None:
    """The docs do not say if a score is raw. A raw score of one text can lie between 0 and 1
    itself, so its own value does not tell."""
    with serve_reranker(lambda q, text: raw_score(shared_words(q, text))) as server:
        use(monkeypatch, server)
        scores = CloudflareReranker(ACCOUNT).rate(QUESTION, texts)

    expected = [shared_words(QUESTION, text) for text in texts]
    assert scores == pytest.approx(expected, abs=1e-4)


def test_a_very_large_raw_score_is_no_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with serve_reranker(lambda _, text: 1e6 if text == "good" else -1e6) as server:
        use(monkeypatch, server)
        scores = CloudflareReranker(ACCOUNT).rate(QUESTION, ["good", "bad"])

    assert scores == [1.0, 0.0]


@pytest.mark.parametrize(
    "said",
    [
        answer((0, 0.5), (2, 0.1)),
        answer((0, 0.5), (0, 0.5), (2, 0.1)),
        answer((0, 0.5), (1, 0.5), (3, 0.1)),
        answer((0, 0.5), (1, 0.5), (2, 0.1), (3, 0.1)),
        answer((0, 0.5), (1, math.nan), (2, 0.1)),
        answer((0, 0.5), (1, math.inf), (2, 0.1)),
        answer((0, 0.5), (1, None), (2, 0.1)),
        answer((0, 0.5), (1, "high"), (2, 0.1)),
        (200, b'{"result": null, "success": true}'),
        (200, b"<html>"),
        (200, b""),
    ],
    ids=[
        *("a-text-without-a-score", "a-double-id", "a-wrong-id", "one-too-many", "not-a-number"),
        *("infinity", "null", "a-word", "no-result", "not-json", "empty"),
    ],
)
def test_an_answer_that_is_not_one_score_per_text_is_refused_as_a_whole(
    monkeypatch: pytest.MonkeyPatch, said: tuple[int, bytes]
) -> None:
    """Two texts and the one that vecbench adds need the ids 0, 1 and 2."""
    with serve_reranker(answer=said) as server:
        use(monkeypatch, server)
        with pytest.raises(RelevanceError, match="is not one usable score per text"):
            CloudflareReranker(ACCOUNT).rate(QUESTION, ["a", "b"])


# --- when Cloudflare refuses or is silent ------------------------------------------------------


def refusal(status: int, code: int, message: str) -> tuple[int, bytes]:
    errors = [{"code": code, "message": message}]
    return status, json.dumps({"result": None, "success": False, "errors": errors}).encode()


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (refusal(401, 10000, "Authentication error"), r"\(401\): Authentication error.*account ID"),
        (refusal(403, 3023, "Service unavailable for account"), r"\(403\): Service unavailable"),
        (
            refusal(429, 3036, "You have used up your free amount"),
            "429: You have used up your free",
        ),
        (refusal(413, 3006, "Request is too large"), "error 413: Request is too large"),
        ((502, b"<html>bad gateway</html>"), "error 502: <html>bad gateway"),
        ((500, b""), "error 500"),
    ],
    ids=["wrong-token", "blocked", "used-up", "too-large", "not-json", "empty"],
)
def test_a_refusal_says_why_in_the_words_of_the_service(
    monkeypatch: pytest.MonkeyPatch, said: tuple[int, bytes], expected: str
) -> None:
    with serve_reranker(answer=said) as server:
        use(monkeypatch, server)
        with pytest.raises(RelevanceError, match=expected) as raised:
            CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)

    assert "\n" not in str(raised.value)


@pytest.mark.parametrize("status", [401, 404, 500])
def test_no_message_shows_the_token_or_the_account(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    filler = "x" * 170  # so that a cut at 200 characters falls into the secrets
    for said in (
        refusal(status, 7003, f"no route to /accounts/{ACCOUNT_ID}/ai with {TOKEN}"),
        refusal(status, 7003, f"{filler} {ACCOUNT_ID} {TOKEN}"),
        (status, f"{filler}{TOKEN}{ACCOUNT_ID}".encode()),
    ):
        with serve_reranker(answer=said) as server:
            use(monkeypatch, server)
            with pytest.raises(RelevanceError) as raised:
                CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)

        assert TOKEN[:4] not in str(raised.value)
        assert ACCOUNT_ID[:8] not in str(raised.value)
        assert "***" in str(raised.value)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """It would send the token, the question and the texts to another host."""
    with (
        serve_reranker() as other,
        serve_reranker(answer=(status, b""), location=other.url) as server,
    ):
        use(monkeypatch, server)
        with pytest.raises(RelevanceError, match="sends the request to another address"):
            CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)

    assert (other.requests, other.keys) == ([], [])


def test_a_silent_service_ends_in_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relevance, "REQUEST_TIMEOUT_S", 0.2)

    with serve_reranker(held=threading.Event()) as server:
        use(monkeypatch, server)
        with pytest.raises(RelevanceError, match=r"did not answer within 0\.2 s"):
            CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)


def test_a_service_that_cannot_be_reached_is_a_clear_message() -> None:
    with pytest.raises(RelevanceError, match=r"cannot reach 127\.0\.0\.1:1:"):
        CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)


def test_an_answer_that_never_ends_is_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relevance, "MAX_ANSWER_BYTES", 1_000)

    with serve_reranker(answer=(200, b" " * 2_000)) as server:
        use(monkeypatch, server)
        with pytest.raises(RelevanceError, match="too large"):
            CloudflareReranker(ACCOUNT).rate(QUESTION, TEXTS)


# --- the user's account ------------------------------------------------------------------------


def test_an_account_is_read_as_it_was_pasted() -> None:
    account = CloudflareAccount.pasted(f" {ACCOUNT_ID.upper()}\n", f"\t{TOKEN} ")

    assert account == ACCOUNT


def test_an_account_shows_neither_its_id_nor_its_token() -> None:
    for shown in (repr(ACCOUNT), str(ACCOUNT), repr(CloudflareReranker(ACCOUNT))):
        assert ACCOUNT_ID not in shown
        assert TOKEN not in shown


@pytest.mark.parametrize(
    ("account_id", "token", "expected"),
    [
        ("", TOKEN, "account ID"),
        (ACCOUNT_ID[:-1], TOKEN, "account ID"),
        (f"{ACCOUNT_ID}/../x", TOKEN, "account ID"),
        ("me@example.com", TOKEN, "account ID"),
        (ACCOUNT_ID, "", "token"),
        (ACCOUNT_ID, "s3cret\ntoken", "token"),
        (ACCOUNT_ID, "s3cret-tökén", "token"),
    ],
    ids=["no-id", "short", "path", "email", "no-token", "two-lines", "not-ascii"],
)
def test_an_account_that_cannot_be_used_is_refused_without_showing_it(
    account_id: str, token: str, expected: str
) -> None:
    """The ID becomes a part of the address, and the token a header."""
    with pytest.raises(ValueError, match=expected) as raised:
        CloudflareAccount.pasted(account_id, token)

    for secret in (account_id, token):
        assert not secret or secret not in str(raised.value)


def test_a_typed_account_comes_before_the_one_of_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert open_reranker(None) is None
    with serve_reranker() as server:
        use(monkeypatch, server)
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT_ID)
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", f"{TOKEN}\n")
        for typed in (None, CloudflareAccount(ACCOUNT_ID, "typed")):
            reranker = open_reranker(typed)
            assert reranker is not None
            if typed is None:
                assert reranker.rate(QUESTION, [QUESTION]) == [1.0]
            else:
                with pytest.raises(RelevanceError, match="refused"):
                    reranker.rate(QUESTION, [QUESTION])

    assert server.keys == [f"Bearer {TOKEN}", "Bearer typed"]


@pytest.mark.parametrize(
    ("account_id", "token", "told"),
    [(ACCOUNT_ID, "", False), ("", TOKEN, False), ("not-an-id", TOKEN, True)],
    ids=["no-token", "no-id", "no-real-id"],
)
def test_half_an_account_in_the_environment_is_none(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    account_id: str,
    token: str,
    told: bool,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", account_id)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", token)

    with caplog.at_level(logging.DEBUG):
        assert open_reranker(None) is None

    assert ("CLOUDFLARE_ACCOUNT_ID" in caplog.text) == told
    assert TOKEN not in caplog.text
    assert "not-an-id" not in caplog.text


# --- the scores that are kept ------------------------------------------------------------------


def test_only_new_texts_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = RelevanceCache()
    with serve_reranker() as server:
        use(monkeypatch, server)
        reranker = CloudflareReranker(ACCOUNT)
        first = cache.rate(reranker, QUESTION, TEXTS[:3])
        more = cache.rate(reranker, QUESTION, ["a tree", *TEXTS[:3][::-1]])
        again = cache.rate(reranker, QUESTION, TEXTS)

    assert (first.n_sent, more.n_sent, again.n_sent) == (3, 1, 0)
    assert first.scores == pytest.approx([1 / 6, 3 / 6, 1.0])
    assert more.scores == pytest.approx([0.0, 1.0, 3 / 6, 1 / 6])
    assert again.scores == pytest.approx([1 / 6, 3 / 6, 1.0, 0.0])
    assert server.texts == [*TEXTS[:3], "a tree"]
    assert len(server.requests) == 2


def test_a_score_counts_only_for_its_question_and_its_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = RelevanceCache()
    with serve_reranker() as server:
        use(monkeypatch, server)
        reranker = CloudflareReranker(ACCOUNT)
        assert cache.rate(reranker, "a tree", ["a tree"]).scores == [1.0]
        assert cache.rate(reranker, "a cat", ["a tree"]).scores == [0.5]
        monkeypatch.setattr(
            relevance, "BGE_RERANKER", replace(relevance.BGE_RERANKER, name="@cf/other")
        )
        with pytest.raises(RelevanceError):  # it asks, and the stand-in has no other model
            cache.rate(CloudflareReranker(ACCOUNT), "a tree", ["a tree"])

    assert len(server.requests) == 3


def test_equal_texts_are_sent_once_and_missing_ones_never(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = RelevanceCache()
    with serve_reranker() as server:
        use(monkeypatch, server)
        reranker = CloudflareReranker(ACCOUNT)
        rated = cache.rate(reranker, "a tree", ["a tree", None, "a cat", " \n", "a tree"])
        nothing = cache.rate(reranker, "a tree", [None, ""])

    assert (rated.scores, rated.n_sent) == ([1.0, None, 0.5, None, 1.0], 2)
    assert (nothing.scores, nothing.n_sent) == ([None, None], 0)
    assert server.texts == ["a tree", "a cat"]
    assert len(server.requests) == 1


def test_a_failed_request_keeps_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = RelevanceCache()
    with pytest.raises(RelevanceError):
        cache.rate(CloudflareReranker(ACCOUNT), QUESTION, TEXTS)

    with serve_reranker() as server:
        use(monkeypatch, server)
        assert cache.rate(CloudflareReranker(ACCOUNT), QUESTION, TEXTS).n_sent == len(TEXTS)


def test_the_oldest_scores_make_room(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(relevance, "KEPT_SCORES", 3)
    cache = RelevanceCache()
    with serve_reranker() as server:
        use(monkeypatch, server)
        reranker = CloudflareReranker(ACCOUNT)
        # One request may be larger than the room: its own answer is still whole.
        assert cache.rate(reranker, "a", ["a", "b", "c", "d"]).scores == [1.0, 0.0, 0.0, 0.0]
        assert cache.rate(reranker, "a", ["b", "c", "d"]).n_sent == 0
        assert cache.rate(reranker, "a", ["a"]).n_sent == 1


def test_two_requests_at_the_same_time_never_send_a_text_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = RelevanceCache()
    held = threading.Event()
    rated: dict[str, relevance.Rated] = {}

    def wait_for(requests: int) -> None:
        deadline = time.monotonic() + 1
        while len(server.requests) < requests and time.monotonic() < deadline:
            time.sleep(0.01)

    with serve_reranker(held=held) as server:
        use(monkeypatch, server)
        reranker = CloudflareReranker(ACCOUNT)

        def rate(name: str, texts: list[str]) -> None:
            rated[name] = cache.rate(reranker, "a", texts)

        first = threading.Thread(target=rate, args=("first", ["a", "b"]))
        second = threading.Thread(target=rate, args=("second", ["a", "b", "c"]))
        first.start()
        wait_for(1)
        second.start()
        wait_for(2)  # it must not come while the first one is on its way
        held.set()
        first.join()
        second.join()

    assert server.texts == ["a", "b", "c"]
    assert (rated["first"].n_sent, rated["second"].n_sent) == (2, 1)
    assert rated["second"].scores == [1.0, 0.0, 0.0]
