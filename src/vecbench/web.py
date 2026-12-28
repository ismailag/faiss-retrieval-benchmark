"""One POST to a model on the web, with the user's key.

The body holds texts of the user, so it goes to the given address only: a redirect is not followed.
No message shows a secret, not even when the server repeats it.
"""

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import IO
from urllib.parse import urlsplit

_REASON_CHARS = 200


class WebError(Exception):
    """Why a request has no answer: one line for the user, without a secret."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        """The HTTP status of the refusal; None when the server did not answer."""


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


def post_json(
    url: str, body: Mapping[str, object], *, key: str, timeout_s: float, max_bytes: int
) -> bytes:
    """The answer to ``body``, sent with ``key`` as the bearer token unless it is empty.

    ``key`` must be ``sendable``. Raises ``WebError``.
    """
    host = urlsplit(url).netloc

    def shown(reason: object) -> str:
        text = " ".join(str(reason).split())
        # The key first: cut text could still hold a part of it.
        return (text.replace(key, "***") if key else text)[:_REASON_CHARS]

    headers = {"Content-Type": "application/json"}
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
            raise WebError(
                f"{host} answered with error {error.code}: {shown(said or error.reason)}",
                error.code,
            ) from None
    except (OSError, http.client.HTTPException) as error:
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        if isinstance(reason, TimeoutError):
            raise WebError(f"{host} did not answer within {timeout_s:g} s") from None
        raise WebError(f"cannot reach {host}: {shown(reason)}") from None
    if len(answer) > max_bytes:
        raise WebError(f"the answer of {host} is too large")
    return answer
