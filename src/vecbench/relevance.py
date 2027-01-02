"""How relevant a text is to a question, as a reranker predicts it.

A vector search compares two vectors that were made apart. A reranker reads the question and one
text together, so it can tell whether the text answers the question. Its number is a prediction,
not the truth, and vecbench only shows it: it changes no ranking, no recall and no time.

The model runs on the computers of a provider. So the question and the texts leave this computer,
with the user's account there. Nothing here writes or logs them, and no message shows the account.
"""

import hashlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, FiniteFloat, ValidationError

from vecbench.web import WebError, one_line, post_json, sendable

ACCOUNT_VARIABLE = "CLOUDFLARE_ACCOUNT_ID"
TOKEN_VARIABLE = "CLOUDFLARE_API_TOKEN"
REQUEST_TIMEOUT_S = 30.0
"""How long the provider may stay silent."""
MAX_ANSWER_BYTES = 1024 * 1024
"""More than the scores of some hundred texts need as JSON."""
KEPT_SCORES = 20_000
"""The scores of some hundred questions, in a few MB."""

_ACCOUNT_ID = re.compile("[0-9a-f]{32}")
_ANSWERS_NOTHING = "hi"
"""A text that the model rates with every request, next to the real ones. Cloudflare's docs do not
say if a score is raw or already between 0 and 1, and one raw score can lie between them by
chance. The raw score of this text, an example of the model's makers, should be far below 0."""

logger = logging.getLogger(__name__)


class RelevanceError(ValueError):
    """The relevance of the texts is not known, and why. The message holds no secret."""


@dataclass(frozen=True)
class HostedModel:
    """A model that runs on the computers of a provider."""

    provider: str
    name: str
    api_url: str

    @property
    def host(self) -> str:
        """Where the question and the texts go."""
        return urlsplit(self.api_url).netloc


BGE_RERANKER = HostedModel(
    provider="Cloudflare Workers AI",
    name="@cf/baai/bge-reranker-base",
    api_url="https://api.cloudflare.com/client/v4",
)
"""Docs, read on 2026-12-28: https://developers.cloudflare.com/workers-ai/models/bge-reranker-base/"""


class Reranker(Protocol):
    """A model that reads a question together with a text. Any provider can stand behind it."""

    @property
    def model(self) -> HostedModel: ...

    def rate(self, question: str, texts: Sequence[str]) -> list[float]:
        """The predicted relevance of each text, in order: from 0 (none) to 1.

        Raises ``RelevanceError`` unless every text has a usable score.
        """
        ...


@dataclass(frozen=True)
class CloudflareAccount:
    """The user's account at Cloudflare. Its text form shows neither value."""

    account_id: str = field(repr=False)
    api_token: str = field(repr=False)

    def __post_init__(self) -> None:
        # The ID becomes a part of the address, and the token a header.
        if not _ACCOUNT_ID.fullmatch(self.account_id):
            raise ValueError("a Cloudflare account ID has 32 characters: 0 to 9 and a to f")
        if not (self.api_token and sendable(self.api_token)):
            raise ValueError("the API token is empty or has characters that no token can have")

    @classmethod
    def pasted(cls, account_id: str, api_token: str) -> Self:
        """Without the spaces and line ends that come with a copy. Raises ``ValueError``."""
        return cls(account_id.strip().lower(), api_token.strip())


def _account_of_the_environment() -> CloudflareAccount | None:
    account_id = os.environ.get(ACCOUNT_VARIABLE)
    api_token = os.environ.get(TOKEN_VARIABLE)
    if not (account_id and api_token):
        return None
    try:
        return CloudflareAccount.pasted(account_id, api_token)
    except ValueError as error:
        logger.warning("ignoring %s and %s: %s", ACCOUNT_VARIABLE, TOKEN_VARIABLE, error)
        return None


class _Score(BaseModel):
    id: int
    score: FiniteFloat


class _Result(BaseModel):
    response: list[_Score]


class _Answer(BaseModel):
    result: _Result


class _Error(BaseModel):
    message: str


class _Refusal(BaseModel):
    errors: list[_Error]


def _sigmoid(raw: float) -> float:
    # Two forms of the same function: exp of a large positive number is an error.
    return 1 / (1 + math.exp(-raw)) if raw >= 0 else math.exp(raw) / (1 + math.exp(raw))


class CloudflareReranker:
    """BGE Reranker Base on Cloudflare Workers AI."""

    def __init__(self, account: CloudflareAccount) -> None:
        self.model = BGE_RERANKER
        self._account = account

    def rate(self, question: str, texts: Sequence[str]) -> list[float]:
        contexts = [{"text": text} for text in (*texts, _ANSWERS_NOTHING)]
        # Without top_k, the docs do not promise a score for every text.
        answer = self._post({"query": question, "contexts": contexts, "top_k": len(contexts)})
        try:
            items = sorted(_Answer.model_validate_json(answer).result.response, key=lambda i: i.id)
            if [item.id for item in items] != list(range(len(contexts))):
                raise ValueError("not one score per text")
        except ValueError:  # pydantic's too
            raise RelevanceError(
                f"the answer of {self.model.host} is not one usable score per text"
            ) from None
        scores = [item.score for item in items]
        if any(not 0 <= score <= 1 for score in scores):
            scores = [_sigmoid(score) for score in scores]
        return scores[:-1]

    def _post(self, body: dict[str, object]) -> bytes:
        account = self._account
        try:
            return post_json(
                f"{self.model.api_url}/accounts/{account.account_id}/ai/run/{self.model.name}",
                body,
                key=account.api_token,
                secrets=(account.account_id,),
                timeout_s=REQUEST_TIMEOUT_S,
                max_bytes=MAX_ANSWER_BYTES,
            )
        except WebError as error:
            raise RelevanceError(self._why(error)) from None

    def _why(self, error: WebError) -> str:
        """In Cloudflare's own words, when its answer holds them in the usual form."""
        if not error.said:
            return str(error)
        try:
            refusal = _Refusal.model_validate_json(error.said)
            said = one_line(" ".join(e.message for e in refusal.errors))
        except ValidationError:
            said = one_line(error.said)
        if error.status in (401, 403):
            return (
                f"{self.model.host} refused the request ({error.status}): {said}. Check the "
                "account ID, the token and its permissions: Workers AI - Read and Workers AI - Edit"
            )
        return f"{self.model.host} answered with error {error.status}: {said}"


def open_reranker(typed: CloudflareAccount | None) -> Reranker | None:
    """The reranker with the account that the user typed, else with the one of the environment.

    None without an account.
    """
    account = typed or _account_of_the_environment()
    return None if account is None else CloudflareReranker(account)


@dataclass(frozen=True)
class Rated:
    """The predicted relevance of some texts for one question."""

    scores: list[float | None]
    """In the order of the texts; None for a text that is missing or blank."""
    n_sent: int
    """Texts that were sent to the model now. The others were rated before, or are equal."""


def _key(model: HostedModel, question: str, text: str) -> bytes:
    whole = json.dumps([model.provider, model.name, question, text])
    return hashlib.sha256(whole.encode()).digest()


class RelevanceCache:
    """Keeps the scores, so that no text is sent twice for the same question.

    In memory only, and its keys are hashes: it holds no question and no text. Safe to use from
    several threads.
    """

    def __init__(self) -> None:
        self._scores: dict[bytes, float] = {}
        self._lock = threading.Lock()

    def rate(self, reranker: Reranker, question: str, texts: Sequence[str | None]) -> Rated:
        """Raises ``RelevanceError`` when the model gives no usable answer, and keeps nothing."""
        keys: list[bytes | None] = []
        wanted: dict[bytes, str] = {}
        for text in texts:
            if text is None or not text.strip():
                keys.append(None)
                continue
            key = _key(reranker.model, question, text)
            keys.append(key)
            wanted[key] = text
        # The lock is held during the request: a second one waits, and then finds these scores.
        with self._lock:
            scores = {key: self._scores[key] for key in wanted if key in self._scores}
            new = {key: text for key, text in wanted.items() if key not in scores}
            if new:
                rated = dict(zip(new, reranker.rate(question, list(new.values())), strict=True))
                scores |= rated
                self._scores |= rated
                for oldest in list(self._scores)[: max(0, len(self._scores) - KEPT_SCORES)]:
                    del self._scores[oldest]
        return Rated(scores=[None if key is None else scores[key] for key in keys], n_sent=len(new))
