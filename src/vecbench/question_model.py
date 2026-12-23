"""The model that turns a typed question into a vector: BGE-M3 here, or the user's own model.

A question can be compared only with vectors of its own model, and a database does not tell which
model made its vectors. So a model is checked before it takes questions (``check_model``): it
embeds some of the stored texts again, and its vectors must be close to the stored ones. A model
that passes is recorded in the data folder, for these vectors only.

The user's own model is a web address with an OpenAI-style ``/embeddings`` route. The checked texts
and every question are sent there. Its API key comes from the caller or the environment; it is
never written, and no message shows it.
"""

import http.client
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal
from urllib.parse import urlsplit

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vecbench.embed import (
    BGE_M3,
    MODELS_FOLDER,
    Embedded,
    Embedder,
    EmbeddingError,
    fetch_model,
    load_embedder,
)
from vecbench.files import write_atomically
from vecbench.retrieval import open_dataset
from vecbench.search import normalize_rows
from vecbench.sources import Progress
from vecbench.store import Manifest, read_manifest, read_passages

QUESTION_MODELS_FOLDER = ".question-models"
"""Folder of the checked models inside the data folder. Dataset names cannot start with a dot, so
it never collides with a stored dataset."""
KEY_VARIABLE = "QUESTION_MODEL_API_KEY"
"""Environment variable with the API key of the user's own model."""
REQUEST_TIMEOUT_S = 60.0
"""How long the model may stay silent. A local server first loads its model."""
MAX_ANSWER_BYTES = 32 * 1024 * 1024
"""More than the vectors of ``CHECKED_TEXTS`` texts need as JSON (about 2 MB at 4,096-d)."""
_REASON_CHARS = 200

CHECKED_TEXTS = 20
_CHECK_SEED = 0
MIN_FOUND = 0.9
"""Share of the checked texts whose nearest stored vector must be their own. Not all of them: with
small differences between two versions of a model, a near copy of a text can come first."""
MIN_SIMILARITY = 0.85
"""Lowest median cosine similarity between a text's new and stored vector. Probe (2026-12-23,
BGE-M3 int8, 20 of 150 docstrings of the Python standard library): 1.00 for the same text, 0.94 to
0.98 with a prefix or a title in front or in lower case, 0.89 for its first half, 0.72 when the
vectors of all tokens are averaged instead of the first one taken, and 0.00 for unrelated vectors.
The averaged vectors still found their own text every time, so ``MIN_FOUND`` is not enough."""
_UNRELATED = 0.3
"""Below this median similarity a failed check names another model as the likely reason."""

logger = logging.getLogger(__name__)


class QuestionModel(BaseModel):
    """What embeds the questions to a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    url: str | None = None
    """Address of an OpenAI-style API; None for BGE-M3 on this computer."""
    question_prefix: str = ""
    """Text that the model wants in front of each question, for example ``query: ``."""

    @property
    def host(self) -> str | None:
        """Where the questions go, with the port; None when they stay on this computer."""
        return None if self.url is None else urlsplit(self.url).netloc


BUILT_IN = QuestionModel(name=BGE_M3.name)


class ModelCheck(BaseModel):
    """How well a model repeats the stored vectors of a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    texts: int = Field(ge=1)
    """Stored texts that were embedded again."""
    found: int = Field(ge=0)
    """Texts whose nearest stored vector is their own, or an equal one."""
    similarity: float
    """Median cosine similarity between a text's new and stored vector."""
    truncated: int = Field(ge=0)
    """Texts longer than the model reads, if the model tells."""

    @property
    def passed(self) -> bool:
        return self.found >= MIN_FOUND * self.texts and self.similarity >= MIN_SIMILARITY


class _CheckedModel(BaseModel):
    """The file in ``QUESTION_MODELS_FOLDER``: a model that passed the check for a dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = 1
    dataset_sha256: str
    """The vectors that were checked. Other vectors need a new check."""
    model: QuestionModel
    check: ModelCheck
    checked_at: datetime


@dataclass(frozen=True)
class Question:
    """A typed question and the model that embeds it."""

    text: str
    model: QuestionModel
    api_key: str | None = None

    def __repr__(self) -> str:
        return f"Question(model={self.model.name!r})"  # neither the question nor the key


def model_url(url: str) -> str:
    """The base address of an OpenAI-style API, without a last slash or ``/embeddings``.

    Raises ``ValueError`` for an address that can hold a user name, a password or a key, because
    the address is stored and shown.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("the model URL must start with http:// or https:// and name a host")
    if any(mark in url for mark in "@?#"):
        raise ValueError(
            "the model URL may hold only a host, a port and a path, because it is stored: "
            f"put the key in {KEY_VARIABLE}, not in the URL"
        )
    return url.rstrip("/").removesuffix("/embeddings").rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would send the key and the texts to a host that the user did not name."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        return None


class _AnswerItem(BaseModel):
    index: int
    embedding: list[float]


class _Answer(BaseModel):
    data: list[_AnswerItem]


class WebEmbedder:
    """A model behind an OpenAI-style ``/embeddings`` route. Safe to use from several threads."""

    def __init__(self, url: str, name: str, *, api_key: str | None = None) -> None:
        """``api_key`` None reads the ``QUESTION_MODEL_API_KEY`` environment variable."""
        self._url = f"{model_url(url)}/embeddings"
        self._host = urlsplit(url).netloc
        self._name = name
        self._key = (api_key or os.environ.get(KEY_VARIABLE) or "").strip()
        if not (self._key.isascii() and self._key.isprintable()):
            # http.client would refuse it too, with the key in its message.
            raise EmbeddingError("the API key of the model has characters that no key can have")
        self._opener = urllib.request.build_opener(_NoRedirect)

    def embed(self, texts: Sequence[str]) -> Embedded:
        """One vector per text, in order, from one request.

        ``truncated`` is 0: the API does not tell whether the model cut a text.
        """
        answer = self._post({"model": self._name, "input": list(texts)})
        try:
            items = sorted(_Answer.model_validate_json(answer).data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(texts))):
                raise ValueError("not one vector per text")
            vectors = normalize_rows(np.array([item.embedding for item in items]))
        except ValueError as error:  # pydantic's too; its message would repeat the answer
            raise EmbeddingError(
                f"the answer of {self._host} is not one usable vector per text: is this the "
                "address of an OpenAI-style API?"
            ) from error
        return Embedded(vectors=vectors, truncated=0)

    def _post(self, body: dict[str, object]) -> bytes:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(
            self._url, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            with self._opener.open(request, timeout=REQUEST_TIMEOUT_S) as response:
                answer: bytes = response.read(MAX_ANSWER_BYTES + 1)
        except urllib.error.HTTPError as error:
            with error:
                raise EmbeddingError(self._refusal(error)) from None
        except (OSError, http.client.HTTPException) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            if isinstance(reason, TimeoutError):
                raise EmbeddingError(
                    f"{self._host} did not answer within {REQUEST_TIMEOUT_S:g} s"
                ) from None
            raise EmbeddingError(f"cannot reach {self._host}: {self._shown(reason)}") from None
        if len(answer) > MAX_ANSWER_BYTES:
            raise EmbeddingError(f"the answer of {self._host} is too large for {self._name}")
        return answer

    def _refusal(self, error: urllib.error.HTTPError) -> str:
        if error.code in (401, 403):
            return (
                f"{self._host} refused the request ({error.code}): it needs an API key that may "
                f"use {self._name} ({KEY_VARIABLE})"
            )
        if 300 <= error.code < 400:
            return f"{self._host} sends the request to another address: give that address"
        try:
            said = error.read(MAX_ANSWER_BYTES).decode("utf-8", "replace")
        except (OSError, http.client.HTTPException):
            said = ""
        return f"{self._host} answered with error {error.code}: {self._shown(said or error.reason)}"

    def _shown(self, reason: object) -> str:
        text = " ".join(str(reason).split())
        # The key first: cut text could still hold a part of it.
        return (text.replace(self._key, "***") if self._key else text)[:_REASON_CHARS]


def open_model(
    data_dir: Path, model: QuestionModel, api_key: str | None = None
) -> Embedder | WebEmbedder:
    """The model, ready to embed. Never downloads.

    Raises ``EmbeddingError`` when the model cannot be used.
    """
    if model.url is None:
        return load_embedder(data_dir / MODELS_FOLDER, BGE_M3)
    return WebEmbedder(model.url, model.name, api_key=api_key)


def _no_text(dataset: str) -> str:
    return f"dataset {dataset!r} holds no text to check a model with: import it again with its text"


def compare_with_stored(
    data_dir: Path, dataset: str, embedder: Embedder | WebEmbedder, *, text_prefix: str = ""
) -> ModelCheck:
    """Embed some stored texts again and compare the vectors with the stored ones.

    ``text_prefix`` is what stood in front of each text when its vector was made. The texts are a
    seeded sample, and each new vector is searched among all vectors that a question would search.
    """
    manifest = read_manifest(data_dir, dataset)
    data = open_dataset(data_dir, dataset)
    passages = read_passages(data_dir, dataset, data.rows.tolist())
    if passages is None:
        raise EmbeddingError(_no_text(dataset))
    texts = [(i, p.text) for i, p in enumerate(passages) if p.text is not None and p.text.strip()]
    if not texts:
        raise EmbeddingError(_no_text(dataset))
    count = min(CHECKED_TEXTS, len(texts))
    drawn = np.random.default_rng(_CHECK_SEED).choice(len(texts), size=count, replace=False)
    ids = np.array([texts[i][0] for i in drawn])
    embedded = embedder.embed([text_prefix + texts[i][1] for i in drawn])
    if embedded.vectors.shape[1] != manifest.dim:
        raise EmbeddingError(
            f"it is another model than the one of {dataset!r}: it gives "
            f"{embedded.vectors.shape[1]:,} numbers per text, the stored vectors have "
            f"{manifest.dim:,}"
        )
    own = np.sum(embedded.vectors * data.vectors()[ids], axis=1)
    best = data.exact.search(embedded.vectors, 1)[0][:, 0]
    return ModelCheck(
        texts=count,
        # Equal vectors tie, up to the rounding of float32.
        found=int(np.sum(own >= best - 1e-5)),
        similarity=float(np.median(own)),
        truncated=embedded.truncated,
    )


def check_model(
    data_dir: Path,
    dataset: str,
    model: QuestionModel,
    *,
    text_prefix: str = "",
    progress: Progress = lambda _: None,
) -> ModelCheck:
    """Record ``model`` as the question model of ``dataset`` if it repeats the stored vectors.

    Downloads BGE-M3 when it is the model and is not here yet. Raises ``EmbeddingError`` when the
    model fails the check or cannot be used; an earlier model of the dataset then stays.
    """
    manifest = read_manifest(data_dir, dataset)
    if manifest.text is None:
        raise EmbeddingError(_no_text(dataset))
    if model.url is None:
        if manifest.dim != BGE_M3.dim:  # before a download of hundreds of MB
            raise EmbeddingError(
                f"it is another model than the one of {dataset!r}: {model.name} gives "
                f"{BGE_M3.dim:,} numbers per text, the stored vectors have {manifest.dim:,}"
            )
        fetch_model(data_dir / MODELS_FOLDER, BGE_M3, progress)
    progress(f"embedding up to {CHECKED_TEXTS} stored texts again with {model.name}")
    embedder = open_model(data_dir, model)
    check = compare_with_stored(data_dir, dataset, embedder, text_prefix=text_prefix)
    if not check.passed:
        raise EmbeddingError(_why_failed(check))
    path = question_model_path(data_dir, dataset)
    path.parent.mkdir(exist_ok=True)
    checked = _CheckedModel(
        dataset_sha256=manifest.sha256, model=model, check=check, checked_at=datetime.now(UTC)
    )
    write_atomically(path, lambda tmp: tmp.write_text(checked.model_dump_json(indent=2) + "\n"))
    return check


def _why_failed(check: ModelCheck) -> str:
    """One line, because a job shows the last line of its command."""
    likely = (
        "it is another model"
        if check.similarity < _UNRELATED
        else "it is another version of the model, or the texts were embedded with something in "
        "front of them, such as a title or a prefix"
    )
    cut = (
        f"; {check.truncated} of the texts were too long and cut, which lowers the similarity"
        if check.truncated
        else ""
    )
    return (
        f"the model does not repeat the stored vectors: {check.found} of {check.texts} texts "
        f"found their own vector (needed: {MIN_FOUND:.0%}), median similarity "
        f"{check.similarity:.2f} (needed: {MIN_SIMILARITY:g}). Most likely {likely}{cut}"
    )


def question_model_path(data_dir: Path, dataset: str) -> Path:
    """The record of the model that passed the check for one stored dataset."""
    return data_dir / QUESTION_MODELS_FOLDER / f"{dataset}.json"


def find_question_model(data_dir: Path, manifest: Manifest) -> QuestionModel | None:
    """The model for questions to a stored dataset; None when no model is known to fit.

    The last model that passed the check for these vectors comes first, then BGE-M3 if it made
    the vectors here (``vecbench data embed``).
    """
    path = question_model_path(data_dir, manifest.name)
    if path.is_file():
        try:
            checked = _CheckedModel.model_validate_json(path.read_bytes())
        except ValidationError:
            logger.error("ignoring %s: it is not a record of a checked model", path.name)
        else:
            if checked.dataset_sha256 == manifest.sha256:
                return checked.model
    if manifest.embedding is not None and manifest.embedding.sha256 == BGE_M3.model.sha256:
        return BUILT_IN
    return None
