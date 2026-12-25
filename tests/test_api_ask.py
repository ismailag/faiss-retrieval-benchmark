"""The playground API on a dataset whose text was embedded here: search with a typed question."""

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tiny_model
from fastapi.testclient import TestClient

from vecbench import question_model
from vecbench.api import create_app
from vecbench.embed import MODELS_FOLDER, embed_dataset, fetch_model, load_embedder
from vecbench.playground import StoredPlayground, stored_view
from vecbench.store import Passage, Source, SourceText, load_dataset, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
TEXTS = [
    " ".join(words)
    for size in (1, 2, 3, 4)
    for words in itertools.combinations_with_replacement(tiny_model.WORDS[3:], size)
]
"""209 texts, each with its own words: the vector of a text does not depend on their order."""
VIEW: dict[str, Any] = {"dim": 2, "seed": 3, "n_points": 1_000}
ASK: dict[str, Any] = {
    "dataset": VIEW,
    "question": "city river",
    "k": 5,
    "hnsw": {"m": 16, "ef_construction": 100, "ef_search": 64},
}
URL = "/api/playground/stored/{}/search"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """ "docs": vectors from elsewhere, with text. "docs-tiny": the same text, embedded here.
    "docs-held": also embedded here, with two of its own texts held out as queries."""
    root = tmp_path_factory.mktemp("data")
    model = tiny_model.publish(tmp_path_factory.mktemp("published"))
    fetch_model(root / MODELS_FOLDER, model)
    rng = np.random.default_rng(1)
    write_dataset(
        root,
        "docs",
        rng.normal(size=(len(TEXTS), 6)),
        rng.normal(size=(2, 6)),
        source=PRIVATE,
        text=SourceText(
            field="body",
            base=[Passage(f"p{i}", t) for i, t in enumerate(TEXTS)],
            queries=[Passage("q0", "river"), Passage("q1", "tree")],
        ),
    )
    embedder = load_embedder(root / MODELS_FOLDER, model)
    embed_dataset(root, "docs", "docs-tiny", embedder)
    held = ["tree tree city", "ship ship war"]
    kept = [t for t in TEXTS if sorted(t.split()) not in [sorted(h.split()) for h in held]]
    write_dataset(
        root,
        "held-source",
        rng.normal(size=(len(kept), 6)),
        rng.normal(size=(2, 6)),
        source=PRIVATE,
        query_split="held_out",
        split_seed=0,
        text=SourceText(
            field="body",
            base=[Passage(f"p{i}", t) for i, t in enumerate(kept)],
            queries=[Passage(f"held-{i}", t) for i, t in enumerate(held)],
        ),
    )
    embed_dataset(root, "held-source", "docs-held", embedder)
    return root


@pytest.fixture
def client(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API with the tiny model in the place of BGE-M3."""
    published = tiny_model.publish(tmp_path / "published")
    monkeypatch.setattr(question_model, "BGE_M3", published)
    return TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))


def _exact_ids(data_dir: Path, question: str, k: int) -> list[int]:
    """Brute force over the whole dataset, which the sample holds in order."""
    base = load_dataset(data_dir, "docs-tiny").base
    return [int(i) for i in np.argsort(-(base @ tiny_model.expected_vector(question)))[:k]]


@pytest.mark.usefixtures("client")  # the tiny model in the place of BGE-M3
def test_a_model_on_this_computer_takes_no_key(data_dir: Path, tmp_path: Path) -> None:
    local = TestClient(create_app(results_dir=tmp_path / "r", data_dir=data_dir, local=True))

    response = local.put("/api/datasets/docs-tiny/model-key", json={"api_key": "k"})

    assert response.status_code == 404
    assert "go to no web address" in response.json()["detail"]


def test_a_question_finds_the_texts_nearest_to_its_own_vector(
    client: TestClient, data_dir: Path
) -> None:
    response = client.post(URL.format("docs-tiny"), json=ASK)

    assert response.status_code == 200
    body = response.json()
    assert body["exact"]["ids"] == _exact_ids(data_dir, "city river", 5)
    assert body["exact"]["ids"][0] == TEXTS.index("river city")
    assert body["exact"]["scores"][0] == pytest.approx(1.0, abs=1e-6)
    assert body["metric"] == "cosine"
    assert body["embed_ms"] > 0


@pytest.mark.parametrize("dim", [2, 3])
def test_a_question_is_drawn_near_the_text_it_matches(
    client: TestClient, data_dir: Path, dim: int
) -> None:
    spec = StoredPlayground(root=data_dir, name="docs-tiny", seed=3, n_points=1_000, dim=dim)
    points = stored_view(spec).points

    body = client.post(
        URL.format("docs-tiny"), json={**ASK, "dataset": {**VIEW, "dim": dim}}
    ).json()

    assert len(body["query"]) == dim
    distances = np.linalg.norm(points - np.array(body["query"]), axis=1)
    # The question has exactly this text's vector, so the map places it among the nearest dots.
    assert distances[TEXTS.index("river city")] <= np.sort(distances)[10]
    nearest = set(np.argsort(distances)[:5].tolist())
    assert body["map_recall"] == len(nearest & set(body["exact"]["ids"])) / 5


def test_the_same_question_gives_the_same_answer_twice(client: TestClient) -> None:
    first, second = (client.post(URL.format("docs-tiny"), json=ASK).json() for _ in range(2))

    for body in (first, second):
        del body["timing_us"], body["embed_ms"]
    assert first == second


def test_a_held_out_text_is_found_by_its_own_question(client: TestClient, data_dir: Path) -> None:
    """The import holds vectors out as test queries. They are the user's texts all the same."""
    body = client.post(
        URL.format("docs-held"), json={**ASK, "question": "ship ship war", "k": 3}
    ).json()

    n_base = load_dataset(data_dir, "docs-held").manifest.n_base
    assert body["exact"]["ids"][0] == n_base + 1
    assert body["exact"]["scores"][0] == pytest.approx(1.0, abs=1e-6)
    texts = {p["row"]: (p["id"], p["text"]) for p in body["passages"]}
    assert texts[n_base + 1] == ("held-1", "ship ship war")
    assert body["n_searched"] == n_base + 2


def test_a_question_works_with_ivf(client: TestClient, data_dir: Path) -> None:
    body = client.post(
        URL.format("docs-tiny"), json={**ASK, "hnsw": None, "ivf": {"nlist": 4, "nprobe": 4}}
    ).json()

    assert body["approx_index"] == "ivf"
    assert body["recall"] == 1.0  # every cell scanned
    assert body["approx"]["ids"] == _exact_ids(data_dir, "city river", 5)


def test_a_spot_still_searches_a_dataset_embedded_here(client: TestClient) -> None:
    body = client.post(
        URL.format("docs-tiny"), json={**ASK, "question": None, "query": [1.0, -2.0]}
    ).json()

    assert body["query"] == [1.0, -2.0]
    assert body["embed_ms"] is None


@pytest.mark.parametrize("index", [{}, {"hnsw": None, "ivf": {"nlist": 4, "nprobe": 2}}])
def test_a_question_needs_no_map(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, index: dict[str, Any]
) -> None:
    """A map takes up to minutes to draw, and the search does not use it."""
    with_map = client.post(URL.format("docs-tiny"), json={**ASK, **index}).json()

    def no_map(*_: Any) -> None:
        raise AssertionError("the map was drawn")

    monkeypatch.setattr("vecbench.playground._stored_map", no_map)
    response = client.post(URL.format("docs-tiny"), json={**ASK, **index, "dataset": None})

    assert response.status_code == 200, response.text
    without = response.json()
    for part in ("exact", "approx", "matched_ids", "missed_ids", "recall", "passages"):
        assert without[part] == with_map[part]
    assert (without["query"], without["positions"], without["map_recall"]) == ([], None, None)
    if index:
        assert without["ivf"]["points_compared"] == with_map["ivf"]["points_compared"]
        assert (without["ivf"]["centroids"], without["ivf"]["cell_of_point"]) == ([], [])


def test_a_spot_needs_its_map(client: TestClient) -> None:
    body = {**ASK, "question": None, "query": [0.0, 0.0], "dataset": None}

    response = client.post(URL.format("docs-tiny"), json=body)

    assert response.status_code == 422
    assert "a spot needs the map that it is on" in response.text


@pytest.mark.parametrize(
    "change",
    [
        {"query": [1.0, 2.0]},
        {"question": None},
        {"question": ""},
        {"question": " \n "},
        {"question": "x" * 1_001},
        {"question": 7},
    ],
    ids=["spot-and-question", "neither", "empty", "blank", "too-long", "number"],
)
def test_a_search_needs_one_spot_or_one_question(
    client: TestClient, change: dict[str, Any]
) -> None:
    assert client.post(URL.format("docs-tiny"), json={**ASK, **change}).status_code == 422


def test_a_rejected_question_is_not_echoed(client: TestClient) -> None:
    response = client.post(URL.format("docs-tiny"), json={**ASK, "question": "secret " * 200})

    assert response.status_code == 422
    assert "secret" not in response.text


def test_a_question_needs_vectors_of_the_same_model(client: TestClient) -> None:
    response = client.post(URL.format("docs"), json=ASK)

    assert response.status_code == 422
    assert "vecbench data embed --from docs" in response.json()["detail"]


def test_a_question_without_the_model_file_is_unavailable(
    client: TestClient, data_dir: Path, tmp_path: Path
) -> None:
    """The dataset came with its vectors, but nobody downloaded the model here."""
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "docs-tiny").symlink_to(data_dir / "docs-tiny")
    alone = TestClient(create_app(results_dir=tmp_path / "r", data_dir=bare))

    response = alone.post(URL.format("docs-tiny"), json=ASK)

    assert response.status_code == 503
    assert "vecbench data embed" in response.json()["detail"]
    assert str(tmp_path) not in response.text


def test_datasets_say_which_of_them_take_questions(client: TestClient) -> None:
    listed = client.get("/api/playground/datasets").json()

    here = {"name": "bge-m3-int8", "host": None}
    assert {d["name"]: d["question_model"] for d in listed} == {
        "docs": None,
        "docs-held": here,
        "docs-tiny": here,
        "held-source": None,
    }
    # "docs" holds the text, so `vecbench data embed` can make a dataset that takes questions.
    assert all(d["has_text"] for d in listed)


def test_vectors_of_another_embedding_model_take_no_questions(
    data_dir: Path, tmp_path: Path
) -> None:
    """The server embeds questions with BGE-M3; the tiny model made these vectors."""
    client = TestClient(create_app(results_dir=tmp_path / "results", data_dir=data_dir))

    listed = client.get("/api/playground/datasets").json()
    response = client.post(URL.format("docs-tiny"), json=ASK)

    assert not any(d["question_model"] for d in listed)
    assert response.status_code == 422
    assert "are not from bge-m3-int8" in response.json()["detail"]
