"""Text to vectors with BGE-M3, on this machine: ONNX Runtime on the CPU.

The model is a pinned public file (URL, size and SHA-256). ``vecbench data embed`` downloads it
once into the data folder; nothing else here reads the network, and no text leaves the machine.
The int8 version needs about a quarter of the memory of the full model. Only the model is
quantized: the vectors are float32.

``onnxruntime`` and ``tokenizers`` are the optional ``rag`` extra, imported only when a model is
loaded, so a benchmark run never loads them.
"""

import functools
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from vecbench.search import normalize_rows
from vecbench.sources import PinnedFile, Progress, SourceError, fetch_pinned
from vecbench.store import (
    Manifest,
    Passage,
    SourceText,
    StoredEmbedding,
    check_new_dataset,
    read_manifest,
    read_passages,
    write_dataset,
)

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from tokenizers import Tokenizer

MODELS_FOLDER = ".models"
"""Folder of the model files inside the data folder. Dataset names cannot start with a dot, so
it never collides with a stored dataset."""
MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
EMBED_WORKERS = min(8, os.cpu_count() or 1)
"""Texts embedded at the same time, each on one thread. Probe (2026-12-22, i7-1265U, 32 texts of
93 tokens on average, two rounds): 8 calls with 1 thread each took 4.7 and 6.9 s, 4 calls 6.0 and
8.9 s, and one call at a time with 4 threads 14.1 and 10.9 s. The vectors were the same bytes
every time. One short question took 55 ms on 1 thread and 44 ms on 4, with overlapping ranges."""
_REPORT_EVERY = 25
"""Texts between two progress messages: some seconds of work on a laptop."""


class EmbeddingError(ValueError):
    """Text cannot be embedded: the model is missing, does not answer or is the wrong one."""


@dataclass(frozen=True, kw_only=True)
class EmbeddingModel:
    """A pinned ONNX text encoder whose first output is its last hidden state, and whose vector
    for a text is the first token's, scaled to unit length."""

    name: str
    model: PinnedFile
    tokenizer: PinnedFile
    license: str
    """SPDX identifier of the model's license."""
    dim: int
    max_tokens: int
    """Longer texts are cut to this many tokens, special tokens included."""


_BGE_M3_FILES = (
    "https://huggingface.co/Xenova/bge-m3/resolve/4de13258303883538bd53b696b452bf8099f0858"
)
# BAAI/bge-m3 as int8 ONNX, from the Xenova/bge-m3 conversion. Pinned from the files downloaded on
# 2026-12-22; both hashes match those that Hugging Face lists for this commit. The model reads up
# to 8,192 tokens; 512 keeps a request short, and few passages are longer.
BGE_M3 = EmbeddingModel(
    name="bge-m3-int8",
    model=PinnedFile(
        url=f"{_BGE_M3_FILES}/onnx/model_int8.onnx",
        sha256="a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6",
        size_bytes=568_456_694,
    ),
    tokenizer=PinnedFile(
        url=f"{_BGE_M3_FILES}/tokenizer.json",
        sha256="6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
        size_bytes=17_082_821,
    ),
    license="MIT",
    dim=1024,
    max_tokens=512,
)


@dataclass(frozen=True)
class Embedded:
    vectors: NDArray[np.float32]
    """Shape (number of texts, dim), every row of unit length."""
    truncated: int
    """Texts longer than the model's ``max_tokens``: only their start was read."""


class Embedder:
    """A loaded model. Safe to use from several threads."""

    def __init__(
        self, model: EmbeddingModel, session: "InferenceSession", tokenizer: "Tokenizer"
    ) -> None:
        self.model = model
        self._session = session
        self._tokenizer = tokenizer

    def embed(self, texts: Sequence[str], progress: Progress = lambda _: None) -> Embedded:
        """One vector per text, in order.

        Each text is its own model call: in a batch, the padding of the shorter texts would
        change an int8 model's results, so a vector would depend on its neighbors.
        """
        vectors = np.empty((len(texts), self.model.dim), dtype=np.float32)
        truncated = 0
        with ThreadPoolExecutor(EMBED_WORKERS) as pool:
            for i, (vector, was_cut) in enumerate(pool.map(self._embed_one, texts)):
                vectors[i] = vector
                truncated += was_cut
                if (i + 1) % _REPORT_EVERY == 0:
                    progress(f"embedded {i + 1:,} of {len(texts):,} texts")
        return Embedded(vectors=normalize_rows(vectors), truncated=truncated)

    def _embed_one(self, text: str) -> tuple[NDArray[np.float32], bool]:
        encoding = self._tokenizer.encode(text)
        ids = np.array([encoding.ids], dtype=np.int64)
        hidden = self._session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
        # A copy: a view would keep the hidden states of every token in memory.
        first_token: NDArray[np.float32] = hidden[0, 0].copy()
        return first_token, bool(encoding.overflowing)


def _files(models_dir: Path, model: EmbeddingModel) -> tuple[tuple[PinnedFile, Path], ...]:
    folder = models_dir / model.name
    return (model.model, folder / MODEL_FILE), (model.tokenizer, folder / TOKENIZER_FILE)


def fetch_model(
    models_dir: Path, model: EmbeddingModel = BGE_M3, progress: Progress = lambda _: None
) -> None:
    """Download the files of ``model`` that are not in ``models_dir`` yet, and check them all."""
    for pinned, path in _files(models_dir, model):
        fetch_pinned(pinned, path, progress)


_LOADING = threading.Lock()


def load_embedder(models_dir: Path, model: EmbeddingModel = BGE_M3) -> Embedder:
    """The loaded ``model``, checked against its pinned hashes once per process.

    Never downloads. Raises ``EmbeddingError`` when the ``rag`` extra is not installed or a file
    is missing or has other bytes.
    """
    # Without the lock, two first questions at the same time would load the model twice.
    with _LOADING:
        return _load(models_dir, model)


@functools.lru_cache(maxsize=1)
def _load(models_dir: Path, model: EmbeddingModel) -> Embedder:
    # ONNX Runtime sends usage data to Microsoft unless this is set before its import.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    try:
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer
    except ImportError as error:
        raise EmbeddingError("the rag extra is not installed: run `uv sync --extra rag`") from error
    for pinned, path in _files(models_dir, model):
        if not path.is_file():
            raise EmbeddingError(
                f"the embedding model {model.name} is not downloaded: `vecbench data embed` "
                "downloads it"
            )
        try:
            fetch_pinned(pinned, path)
        except SourceError as error:
            raise EmbeddingError(f"{error}; delete the file and download it again") from error
    (_, model_path), (_, tokenizer_path) = _files(models_dir, model)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(model.max_tokens)
    options = SessionOptions()
    options.intra_op_num_threads = 1
    session = InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    return Embedder(model, session, tokenizer)


def _with_text(passages: Sequence[Passage]) -> tuple[list[Passage], list[str]]:
    kept = [(p, p.text) for p in passages if p.text is not None and p.text.strip()]
    return [p for p, _ in kept], [text for _, text in kept]


def embed_dataset(
    root: Path,
    source: str,
    name: str,
    embedder: Embedder,
    progress: Progress = lambda _: None,
) -> Manifest:
    """Embed the text of the stored dataset ``source`` and store it as the new dataset ``name``.

    The new dataset keeps the text, the source ids and the split into base and queries, so the
    same texts are searched and held out. Vectors without text are left out: there is nothing to
    embed. ``source`` does not change.
    """
    check_new_dataset(root, name)
    old = read_manifest(root, source)
    passages = read_passages(root, source, range(old.n_base + old.n_queries))
    if old.text is None or passages is None:
        raise EmbeddingError(
            f"dataset {source!r} holds no text to embed: import it again with --text-field"
        )
    base, base_texts = _with_text(passages[: old.n_base])
    queries, query_texts = _with_text(passages[old.n_base :])
    if not base or not queries:
        raise EmbeddingError(f"dataset {source!r} has no text in its base or in its queries")
    embedded = embedder.embed([*base_texts, *query_texts], progress)
    return write_dataset(
        root,
        name,
        embedded.vectors[: len(base)],
        embedded.vectors[len(base) :],
        source=old.source,
        query_split=old.query_split,
        split_seed=old.split_seed,
        text=SourceText(field=old.text.field, base=base, queries=queries),
        embedding=StoredEmbedding(
            model=embedder.model.name,
            sha256=embedder.model.model.sha256,
            truncated=embedded.truncated,
        ),
    )
