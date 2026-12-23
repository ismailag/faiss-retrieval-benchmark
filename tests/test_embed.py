import sys
from pathlib import Path

import numpy as np
import pytest
import tiny_model

from vecbench import embed
from vecbench.cli import main
from vecbench.embed import (
    BGE_M3,
    MODELS_FOLDER,
    EmbeddingError,
    EmbeddingModel,
    embed_dataset,
    fetch_model,
    load_embedder,
)
from vecbench.sources import SourceError
from vecbench.store import Passage, Source, SourceText, load_dataset, read_passages, write_dataset

SOURCE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)
BASE = ["river city", None, "music", "  ", "war ship tree", "tree"]
QUERIES = ["ship river", None, "city"]


@pytest.fixture
def model(tmp_path: Path) -> EmbeddingModel:
    return tiny_model.publish(tmp_path / "published")


@pytest.fixture
def models_dir(tmp_path: Path, model: EmbeddingModel) -> Path:
    """The model, downloaded."""
    folder = tmp_path / "models"
    fetch_model(folder, model)
    return folder


def _write_texts(root: Path, name: str = "docs") -> None:
    """Vectors of another model, with ids 0.. for the base and q0.. for the queries."""
    rng = np.random.default_rng(0)
    write_dataset(
        root,
        name,
        rng.normal(size=(len(BASE), 5)),
        rng.normal(size=(len(QUERIES), 5)),
        source=SOURCE,
        query_split="held_out",
        split_seed=4,
        text=SourceText(
            field="body",
            base=[Passage(i, t) for i, t in enumerate(BASE)],
            queries=[Passage(f"q{i}", t) for i, t in enumerate(QUERIES)],
        ),
    )


def test_bge_m3_is_pinned_to_one_commit() -> None:
    for file in (BGE_M3.model, BGE_M3.tokenizer):
        assert "/resolve/4de13258303883538bd53b696b452bf8099f0858/" in file.url
        assert len(file.sha256) == 64
    assert (BGE_M3.dim, BGE_M3.max_tokens, BGE_M3.license) == (1024, 512, "MIT")


def test_a_text_becomes_the_unit_vector_of_its_first_token(
    models_dir: Path, model: EmbeddingModel
) -> None:
    texts = ["river city", "music", "war ship tree"]

    result = load_embedder(models_dir, model).embed(texts)

    assert result.vectors.dtype == np.float32
    np.testing.assert_allclose(
        result.vectors, [tiny_model.expected_vector(t) for t in texts], atol=1e-6
    )
    np.testing.assert_allclose(np.linalg.norm(result.vectors, axis=1), 1.0, atol=1e-6)
    assert result.truncated == 0


def test_a_vector_does_not_depend_on_the_texts_around_it(
    models_dir: Path, model: EmbeddingModel
) -> None:
    embedder = load_embedder(models_dir, model)
    texts = ["river", "city music war tree", "ship"] * 20

    together = embedder.embed(texts).vectors

    alone = np.concatenate([embedder.embed([t]).vectors for t in texts])
    assert np.array_equal(together, alone)


def test_long_texts_are_cut_and_counted(models_dir: Path, model: EmbeddingModel) -> None:
    longest = "river city music war"  # with the two special tokens, exactly the limit

    result = load_embedder(models_dir, model).embed([longest, f"{longest} tree ship", "tree"])

    assert result.truncated == 1
    assert np.array_equal(result.vectors[0], result.vectors[1])


def test_embedding_reports_its_progress(models_dir: Path, model: EmbeddingModel) -> None:
    messages: list[str] = []

    load_embedder(models_dir, model).embed(["river"] * 450, messages.append)

    assert messages == ["embedded 200 of 450 texts", "embedded 400 of 450 texts"]


def test_the_model_is_loaded_once(models_dir: Path, model: EmbeddingModel) -> None:
    assert load_embedder(models_dir, model) is load_embedder(models_dir, model)


def test_a_missing_model_says_how_to_get_it(tmp_path: Path, model: EmbeddingModel) -> None:
    with pytest.raises(EmbeddingError, match="not downloaded: `vecbench data embed`"):
        load_embedder(tmp_path / "nothing", model)


@pytest.mark.parametrize("file", [embed.MODEL_FILE, embed.TOKENIZER_FILE])
def test_a_changed_model_file_is_refused(
    models_dir: Path, model: EmbeddingModel, file: str
) -> None:
    path = models_dir / model.name / file
    path.write_bytes(path.read_bytes() + b" ")

    with pytest.raises(EmbeddingError, match="delete the file"):
        load_embedder(models_dir, model)
    with pytest.raises(SourceError, match="SHA-256"):
        fetch_model(models_dir, model)


def test_without_the_extra_the_error_says_how_to_install_it(
    models_dir: Path, model: EmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    with pytest.raises(EmbeddingError, match="uv sync --extra rag"):
        load_embedder(models_dir, model)


def test_usage_data_is_off_before_the_runtime_is_imported(
    tmp_path: Path, models_dir: Path, model: EmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ONNX Runtime reads the switch while it is imported, so setting it later does nothing."""
    stand_in = tmp_path / "stand-in"
    stand_in.mkdir()
    (stand_in / "onnxruntime.py").write_text(
        "import os\n"
        "SEEN = os.environ.get('ORT_DISABLE_TELEMETRY')\n"
        "class SessionOptions: pass\n"
        "class InferenceSession:\n"
        "    def __init__(self, *args, **kwargs): pass\n"
    )
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.syspath_prepend(stand_in)

    load_embedder(models_dir, model)

    assert sys.modules["onnxruntime"].SEEN == "1"
    monkeypatch.delitem(sys.modules, "onnxruntime")


def test_embed_dataset_keeps_the_split_and_the_text(
    tmp_path: Path, models_dir: Path, model: EmbeddingModel
) -> None:
    root = tmp_path / "data"
    _write_texts(root)
    before = load_dataset(root, "docs")

    manifest = embed_dataset(root, "docs", "docs-tiny", load_embedder(models_dir, model))

    stored = load_dataset(root, "docs-tiny")
    np.testing.assert_allclose(
        stored.base,
        [tiny_model.expected_vector(t) for t in ("river city", "music", "war ship tree", "tree")],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        stored.queries, [tiny_model.expected_vector(t) for t in ("ship river", "city")], atol=1e-6
    )
    # Rows without text are gone; the others keep their source ids.
    passages = read_passages(root, "docs-tiny", range(6))
    assert passages is not None
    assert [p.id for p in passages] == [0, 2, 4, 5, "q0", "q2"]
    assert passages[2].text == "war ship tree"
    assert (manifest.query_split, manifest.split_seed) == ("held_out", 4)
    assert manifest.source == before.manifest.source
    assert manifest.embedding is not None
    assert (manifest.embedding.model, manifest.embedding.sha256) == ("tiny", model.model.sha256)
    assert load_dataset(root, "docs").manifest == before.manifest


def test_embed_dataset_needs_text(tmp_path: Path, models_dir: Path, model: EmbeddingModel) -> None:
    write_dataset(tmp_path, "bare", np.eye(4), np.eye(4)[:2], source=SOURCE)

    with pytest.raises(EmbeddingError, match="holds no text"):
        embed_dataset(tmp_path, "bare", "new", load_embedder(models_dir, model))

    assert not (tmp_path / "new").exists()


def test_data_embed_through_the_cli(
    tmp_path: Path,
    model: EmbeddingModel,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("vecbench.cli.BGE_M3", model)
    root = tmp_path / "data"
    _write_texts(root)
    command = ["data", "embed", "--from", "docs", "--name", "new", "--data-dir", str(root)]

    code = main(command)

    out = capsys.readouterr().out
    assert code == 0
    manifest = load_dataset(root, "new").manifest
    assert "embedded docs as new with tiny: 4 base vectors, 2 queries, 8-d" in out
    assert manifest.sha256 in out
    assert "left out without text: 3; cut to the model's input length: 0" in out
    assert (root / MODELS_FOLDER / "tiny" / "model.onnx").is_file()

    assert main(command) == 2
    assert "'new' already exists" in capsys.readouterr().err


def test_data_embed_checks_the_name_before_the_download(
    tmp_path: Path, model: EmbeddingModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("vecbench.cli.BGE_M3", model)
    _write_texts(tmp_path)

    code = main(
        ["data", "embed", "--from", "docs", "--name", "Not Valid", "--data-dir", str(tmp_path)]
    )

    assert code == 2
    assert not (tmp_path / MODELS_FOLDER).exists()


def test_a_dataset_without_text_is_refused_before_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    downloads: list[Path] = []
    monkeypatch.setattr("vecbench.cli.fetch_model", lambda folder, *_: downloads.append(folder))
    write_dataset(tmp_path, "bare", np.eye(3), np.eye(3)[:1], source=SOURCE)

    code = main(["data", "embed", "--from=bare", "--name=new", f"--data-dir={tmp_path}"])

    assert code == 2
    assert "holds no text" in capsys.readouterr().err
    assert downloads == []
