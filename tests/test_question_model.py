"""The check of a question model, and the user's own model behind a web address."""

import json
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import tiny_model
from fake_model import Vector, serve_model, tiny_vector

from vecbench import question_model
from vecbench.cli import main
from vecbench.embed import EmbeddingError
from vecbench.question_model import (
    BUILT_IN,
    Question,
    QuestionModel,
    WebEmbedder,
    check_model,
    find_question_model,
    model_url,
    question_model_path,
)
from vecbench.store import (
    Passage,
    Source,
    SourceText,
    StoredEmbedding,
    read_manifest,
    write_dataset,
)

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
KEY = "s3cret-key"
WORDS = tiny_model.WORDS[3:]
TEXTS = [f"{a} {b} {c}" for i, a in enumerate(WORDS) for b in WORDS[i:] for c in WORDS]


def write(
    root: Path,
    name: str = "docs",
    vector: Callable[[str], Vector] = tiny_vector,
    texts: list[str] | None = None,
    embedding: StoredEmbedding | None = None,
) -> None:
    """A dataset whose vectors ``vector`` made from its texts."""
    texts = TEXTS if texts is None else texts
    vectors = np.array([vector(text) for text in texts])
    passages = [Passage(i, text) for i, text in enumerate(texts)]
    write_dataset(
        root,
        name,
        vectors[:-2],
        vectors[-2:],
        source=PRIVATE,
        query_split="held_out",
        split_seed=0,
        text=SourceText(field="body", base=passages[:-2], queries=passages[-2:]),
        embedding=embedding,
    )


def turned(text: str) -> Vector:
    """An unrelated model: the same vectors in other directions."""
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(tiny_model.DIM, tiny_model.DIM)))[0]
    return [float(v) for v in tiny_model.expected_vector(text) @ turn]


def web(url: str, **changes: str) -> QuestionModel:
    return QuestionModel(name="tiny", url=url, **changes)


# --- the check -------------------------------------------------------------------------------


def test_the_model_that_made_the_vectors_passes(tmp_path: Path) -> None:
    write(tmp_path)

    with serve_model() as server:
        check = check_model(tmp_path, "docs", web(server.url))

    assert (check.texts, check.found) == (20, 20)
    assert check.similarity == pytest.approx(1.0, abs=1e-6)
    assert len(server.texts) == 20
    assert set(server.texts) <= set(TEXTS)
    assert find_question_model(tmp_path, read_manifest(tmp_path, "docs")) == web(server.url)


def test_other_model_fails_the_check(tmp_path: Path) -> None:
    write(tmp_path)

    with serve_model(turned) as server, pytest.raises(EmbeddingError) as raised:
        check_model(tmp_path, "docs", web(server.url))

    message = str(raised.value)
    assert "Most likely it is another model" in message
    assert "of 20 texts found their own vector" in message
    assert "\n" not in message  # a job shows one line
    assert find_question_model(tmp_path, read_manifest(tmp_path, "docs")) is None


def test_a_failed_check_keeps_the_model_that_passed(tmp_path: Path) -> None:
    write(tmp_path)

    with serve_model() as good, serve_model(turned) as bad:
        check_model(tmp_path, "docs", web(good.url))
        with pytest.raises(EmbeddingError):
            check_model(tmp_path, "docs", web(bad.url))

    assert find_question_model(tmp_path, read_manifest(tmp_path, "docs")) == web(good.url)


def test_a_model_with_other_dimensions_says_both(tmp_path: Path) -> None:
    write(tmp_path)

    with (
        serve_model(lambda _: [1.0, 2.0, 3.0]) as server,
        pytest.raises(EmbeddingError, match="gives 3 numbers per text, the stored vectors have 8"),
    ):
        check_model(tmp_path, "docs", web(server.url))


def noisy(size: float) -> Callable[[str], Vector]:
    """The same model with an error of this size, as from another version of it."""
    rng = np.random.default_rng(1)

    def vector(text: str) -> Vector:
        error = rng.normal(size=tiny_model.DIM)
        near = tiny_model.expected_vector(text) + size * error / np.linalg.norm(error)
        return [float(v) for v in near]

    return vector


def test_a_text_that_finds_itself_with_a_low_similarity_is_not_enough(tmp_path: Path) -> None:
    """Averaged instead of first-token vectors do this: near enough to win, too far to trust."""
    far = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
    names = [f"text {i}" for i in range(8)]
    write(tmp_path, texts=names, vector=lambda text: far[names.index(text)])

    def half(text: str) -> Vector:
        at = names.index(text)
        return [1.0 if j == at else 0.4 for j in range(8)]

    with serve_model(half) as server, pytest.raises(EmbeddingError) as raised:
        check_model(tmp_path, "docs", web(server.url))

    assert "8 of 8 texts found their own vector" in str(raised.value)
    assert "another version of the model, or the texts were embedded with something" in str(
        raised.value
    )


def test_a_near_version_of_the_model_passes(tmp_path: Path) -> None:
    write(tmp_path, texts=TEXTS[::12])

    with serve_model(noisy(0.05)) as server:
        check = check_model(tmp_path, "docs", web(server.url))

    assert 0.99 < check.similarity < 1.0


def test_a_text_prefix_is_part_of_what_is_compared(tmp_path: Path) -> None:
    write(tmp_path, vector=lambda text: tiny_vector(f"war war {text}"))

    with serve_model() as server:
        with pytest.raises(EmbeddingError):
            check_model(tmp_path, "docs", web(server.url))
        check = check_model(tmp_path, "docs", web(server.url), text_prefix="war war ")

    assert check.similarity == pytest.approx(1.0, abs=1e-6)


def test_equal_texts_count_as_found(tmp_path: Path) -> None:
    write(tmp_path, texts=["river", "river", "city", "city", "music", "music"])

    with serve_model() as server:
        check = check_model(tmp_path, "docs", web(server.url))

    assert (check.texts, check.found) == (6, 6)


def test_only_texts_are_sent_to_the_model(tmp_path: Path) -> None:
    vectors = np.array([tiny_vector(text) for text in ("river", "city", "music", "tree")])
    write_dataset(
        tmp_path,
        "gaps",
        vectors[:3],
        vectors[3:],
        source=PRIVATE,
        query_split="held_out",
        split_seed=0,
        text=SourceText(
            field="body",
            base=[Passage(0, "river"), Passage(1, None), Passage(2, "  ")],
            queries=[Passage(3, "tree")],
        ),
    )

    with serve_model() as server:
        check = check_model(tmp_path, "gaps", web(server.url))

    assert sorted(server.texts) == ["river", "tree"]
    assert check.found == 2


def test_a_dataset_without_text_cannot_be_checked(tmp_path: Path) -> None:
    write_dataset(tmp_path, "bare", np.eye(4), np.eye(4)[:1], source=PRIVATE)

    with serve_model() as server, pytest.raises(EmbeddingError, match="holds no text"):
        check_model(tmp_path, "bare", web(server.url))

    assert server.texts == []


# --- BGE-M3 on this computer -----------------------------------------------------------------


@pytest.fixture
def tiny_built_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published = tiny_model.publish(tmp_path / "published")
    monkeypatch.setattr(question_model, "BGE_M3", published)


@pytest.mark.usefixtures("tiny_built_in")
def test_vectors_from_a_database_can_pass_with_the_built_in_model(tmp_path: Path) -> None:
    """A collection made with BGE-M3 elsewhere needs no new vectors to take questions."""
    root = tmp_path / "data"
    write(root)
    manifest = read_manifest(root, "docs")
    assert find_question_model(root, manifest) is None

    check = check_model(root, "docs", BUILT_IN)

    assert (check.found, check.texts) == (20, 20)
    assert find_question_model(root, manifest) == BUILT_IN


@pytest.mark.usefixtures("tiny_built_in")
def test_a_wrong_dimension_is_found_before_the_download(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write(root, vector=lambda _: [1.0, 0.0, 0.0])

    with pytest.raises(EmbeddingError, match="gives 8 numbers per text, the stored vectors have 3"):
        check_model(root, "docs", BUILT_IN)

    assert not (root / ".models").exists()


# --- the record ------------------------------------------------------------------------------


def test_a_checked_model_counts_only_for_the_vectors_it_was_checked_on(tmp_path: Path) -> None:
    write(tmp_path / "a")
    with serve_model() as server:
        check_model(tmp_path / "a", "docs", web(server.url))
    write(tmp_path / "b", texts=TEXTS[:50])
    record = question_model_path(tmp_path / "b", "docs")
    record.parent.mkdir()
    record.write_bytes(question_model_path(tmp_path / "a", "docs").read_bytes())

    assert find_question_model(tmp_path / "b", read_manifest(tmp_path / "b", "docs")) is None


def test_an_unreadable_record_is_ignored(tmp_path: Path) -> None:
    write(tmp_path)
    record = question_model_path(tmp_path, "docs")
    record.parent.mkdir()
    record.write_text("not json")

    assert find_question_model(tmp_path, read_manifest(tmp_path, "docs")) is None


def test_a_question_hides_its_text_and_key_when_shown() -> None:
    shown = repr(Question(text="who is ill?", model=BUILT_IN, api_key=KEY))

    assert "ill" not in shown
    assert KEY not in shown


# --- the web address -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "typed",
    ["http://host:1/v1", "http://host:1/v1/", "http://host:1/v1/embeddings"],
)
def test_a_model_url_is_kept_without_its_route(typed: str) -> None:
    assert model_url(typed) == "http://host:1/v1"


@pytest.mark.parametrize(
    "typed",
    [
        *("localhost:11434", "ftp://host/v1", "file:///etc/passwd", "http://", ""),
        *("https://me:pw@host/v1", "https://host/v1?key=abc", "https://host/v1#abc"),
    ],
)
def test_a_model_url_that_cannot_be_used_or_stored_is_refused(typed: str) -> None:
    with pytest.raises(ValueError, match="the model URL"):
        model_url(typed)


def test_the_key_comes_from_the_caller_or_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with serve_model(api_key=KEY) as server:
        WebEmbedder(server.url, "tiny", api_key=KEY).embed(["river"])
        monkeypatch.setenv("QUESTION_MODEL_API_KEY", f"{KEY}\n")
        WebEmbedder(server.url, "tiny").embed(["river"])

    assert server.keys == [f"Bearer {KEY}"] * 2


def test_no_key_is_sent_when_there_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUESTION_MODEL_API_KEY", raising=False)

    with serve_model() as server:
        WebEmbedder(server.url, "tiny").embed(["river"])

    assert server.keys == [None]


def test_vectors_come_in_the_order_of_the_texts() -> None:
    with serve_model() as server:
        vectors = WebEmbedder(server.url, "tiny").embed(["river", "city", "war ship"]).vectors

    expected = [tiny_model.expected_vector(text) for text in ("river", "city", "war ship")]
    np.testing.assert_allclose(vectors, expected, atol=1e-6)


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, b"{}", r"refused the request \(401\).*QUESTION_MODEL_API_KEY"),
        (404, b'{"error": "model tiny not found"}', "error 404: .*model tiny not found"),
        (500, b"", "error 500"),
        (200, b"<html>", "is this the address of an OpenAI-style API"),
        (200, b'{"data": []}', "is this the address of an OpenAI-style API"),
        (200, b'{"data": [{"index": 0, "embedding": [0, 0]}]}', "one usable vector per text"),
        (200, b'{"data": [{"index": 0, "embedding": [1, 1e999]}]}', "one usable vector per text"),
        (200, b'{"data": [{"index": 1, "embedding": [1, 2]}]}', "one usable vector per text"),
    ],
)
def test_an_answer_without_a_vector_is_a_clear_message(
    status: int, body: bytes, expected: str
) -> None:
    with (
        serve_model(answer=(status, body)) as server,
        pytest.raises(EmbeddingError, match=expected),
    ):
        WebEmbedder(server.url, "tiny").embed(["river"])


def test_vectors_of_different_lengths_are_refused() -> None:
    with (
        serve_model(lambda text: [1.0] * len(text)) as server,
        pytest.raises(EmbeddingError, match="one usable vector per text"),
    ):
        WebEmbedder(server.url, "tiny").embed(["river", "sea"])


def test_an_error_never_shows_the_key() -> None:
    filler = "x" * 195  # so that a cut at 200 characters falls into the key
    answer = (500, f"{filler}{KEY}".encode())

    with serve_model(answer=answer) as server, pytest.raises(EmbeddingError) as raised:
        WebEmbedder(server.url, "tiny", api_key=KEY).embed(["river"])

    assert KEY[:3] not in str(raised.value)
    assert "***" in str(raised.value)


def test_a_key_that_cannot_be_sent_is_not_shown() -> None:
    with pytest.raises(EmbeddingError) as raised:
        WebEmbedder("http://127.0.0.1:1/v1", "tiny", api_key="s3cret\nkey")

    assert "s3cret" not in str(raised.value)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed(status: int) -> None:
    """It would send the key and the texts to a host that the user did not name."""
    with (
        serve_model() as other,
        serve_model(answer=(status, b""), location=f"{other.url}/embeddings") as server,
        pytest.raises(EmbeddingError, match="another address"),
    ):
        WebEmbedder(server.url, "tiny", api_key=KEY).embed(["river"])

    assert other.texts == []
    assert other.keys == []


def test_a_silent_model_ends_in_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(question_model, "REQUEST_TIMEOUT_S", 0.2)

    with (
        serve_model(held=threading.Event()) as server,
        pytest.raises(EmbeddingError, match=r"did not answer within 0\.2 s"),
    ):
        WebEmbedder(server.url, "tiny").embed(["river"])


def test_an_address_where_nothing_listens_is_a_clear_message() -> None:
    with pytest.raises(EmbeddingError, match=r"cannot reach 127\.0\.0\.1:1:"):
        WebEmbedder("http://127.0.0.1:1/v1", "tiny").embed(["river"])


def test_an_answer_that_never_ends_is_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(question_model, "MAX_ANSWER_BYTES", 1_000)

    with (
        serve_model(answer=(200, b" " * 2_000)) as server,
        pytest.raises(EmbeddingError, match="too large"),
    ):
        WebEmbedder(server.url, "tiny").embed(["river"])


# --- the command -----------------------------------------------------------------------------


def test_the_command_checks_and_records_a_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path)
    monkeypatch.setenv("QUESTION_MODEL_API_KEY", KEY)
    command = ["model", "check", "--dataset=docs", f"--data-dir={tmp_path}", "--model=tiny"]

    with serve_model(api_key=KEY) as server:
        code = main([*command, f"--url={server.url}/embeddings", "--question-prefix=query: "])

    assert code == 0
    host = server.url.removeprefix("http://").removesuffix("/v1")
    out = capsys.readouterr().out
    assert "20 of 20 stored texts found their own vector again" in out
    assert f"questions go to {host}" in out
    found = find_question_model(tmp_path, read_manifest(tmp_path, "docs"))
    assert found == web(server.url, question_prefix="query: ")
    record = question_model_path(tmp_path, "docs").read_text()
    assert KEY not in record
    assert json.loads(record)["check"]["found"] == 20


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--url=http://127.0.0.1:1/v1"], "belong together"),
        (["--model=tiny"], "belong together"),
        (["--url=nowhere", "--model=tiny"], "the model URL must start with http"),
        (["--url=http://127.0.0.1:1/v1", "--model=tiny"], "cannot reach 127.0.0.1:1"),
    ],
)
def test_the_command_says_why_it_cannot_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str], expected: str
) -> None:
    write(tmp_path)

    code = main(["model", "check", "--dataset=docs", f"--data-dir={tmp_path}", *args])

    assert code == 2
    assert expected in capsys.readouterr().err


def test_the_command_names_a_missing_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["model", "check", "--dataset=absent", f"--data-dir={tmp_path}"])

    assert code == 2
    assert "absent" in capsys.readouterr().err
