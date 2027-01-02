"""One POST to a model on the web, with the user's key.

The body holds texts of the user, so it goes to the given address only: a redirect is not followed.
No message shows a secret, not even when the server repeats it.
"""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import IO
from urllib.parse import urlsplit

_REASON_CHARS = 200
_USER_AGENT = "json-client/1.0"
"""Neutral: it does not tell what the user works with. The name that urllib gives itself is one
that some firewalls refuse."""


class WebError(Exception):
    """Why a request has no answer: one line for the user, without a secret."""

    def __init__(self, message: str, status: int | None = None, said: str = "") -> None:
        super().__init__(message)
        self.status = status
        """The HTTP status of the refusal; None when the server did not answer."""
        self.said = said
        """The whole refusal in the server's words, without the secrets."""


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


def sendable(key: str) -> bool:
    """False for a key that ``http.client`` would refuse with the key in its message."""
    return key.isascii() and key.isprintable()


def one_line(text: str) -> str:
    """The start of a text for a message. Hide the secrets first: a cut one is hard to find."""
    return " ".join(text.split())[:_REASON_CHARS]


def post_json(
    url: str,
    body: Mapping[str, object],
    *,
    key: str,
    secrets: Sequence[str] = (),
    timeout_s: float,
    max_bytes: int,
) -> bytes:
    """The answer to ``body``, sent with ``key`` as the bearer token unless it is empty.

    ``key`` must be ``sendable``. No message shows it, nor the other ``secrets``. Raises
    ``WebError``.
    """
    host = urlsplit(url).netloc

    def hidden(text: str) -> str:
        for secret in filter(None, (key, *secrets)):
            text = text.replace(secret, "***")
        return text

    headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    try:
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=timeout_s) as response:
            answer: bytes = response.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        with error:
            if 300 <= error.code < 400:
                raise WebError(f"{host} sends the request to another address", error.code) from None
            try:
                said = error.read(max_bytes).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                said = ""
            said = hidden(said or str(error.reason))
            raise WebError(
                f"{host} answered with error {error.code}: {one_line(said)}", error.code, said
            ) from None
    except (OSError, http.client.HTTPException) as error:
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        if isinstance(reason, TimeoutError):
            raise WebError(f"{host} did not answer within {timeout_s:g} s") from None
        raise WebError(f"cannot reach {host}: {one_line(hidden(str(reason)))}") from None
    if len(answer) > max_bytes:
        raise WebError(f"the answer of {host} is too large")
    return answer
