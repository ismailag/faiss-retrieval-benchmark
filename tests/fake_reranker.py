"""Cloudflare's hosted reranker for tests: real HTTP in front of a function, as its docs say."""

import json
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from vecbench import relevance

ACCOUNT_ID = "0123456789abcdef" * 2
TOKEN = "s3cret-token"
RAW_LIMIT = 10.0

Score = Callable[[str, str], float]


@dataclass
class FakeReranker:
    """A running server and what it received."""

    url: str
    """Stands for https://api.cloudflare.com/client/v4."""
    requests: list[dict[str, Any]] = field(default_factory=list)
    """The body of each request."""
    keys: list[str | None] = field(default_factory=list)
    """The Authorization header of each request."""
    agents: list[str] = field(default_factory=list)
    """The User-Agent header of each request."""

    @property
    def texts(self) -> list[str]:
        """Every text of a caller, in order: all but the last of each request, which vecbench
        adds itself."""
        return [c["text"] for body in self.requests for c in body["contexts"][:-1]]


def shared_words(question: str, text: str) -> float:
    """The share of the question's words that the text holds."""
    words = set(question.split())
    return len(words & set(text.split())) / len(words)


def raw_score(share: float) -> float:
    """What the model gives before the sigmoid function."""
    if share in (0.0, 1.0):
        return RAW_LIMIT if share else -RAW_LIMIT
    return math.log(share / (1 - share))


@contextmanager
def serve_reranker(
    score: Score = shared_words,
    *,
    answer: tuple[int, bytes] | None = None,
    location: str | None = None,
    held: threading.Event | None = None,
) -> Iterator[FakeReranker]:
    """Serve ``score`` for ``ACCOUNT_ID`` and ``TOKEN`` on a free local port.

    ``answer`` replaces every answer, ``location`` makes it a redirect, and a request waits for
    ``held``, if given.
    """

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            """What a client sends that follows a redirect."""
            server_seen.keys.append(self.headers.get("authorization"))
            self._error(405, 10405, "Method not allowed")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            key = self.headers.get("authorization")
            server_seen.keys.append(key)
            server_seen.agents.append(self.headers["user-agent"])
            server_seen.requests.append(body)
            if held is not None:
                held.wait()
            if answer is not None:
                self._send(*answer)
            elif self.path != f"/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/baai/bge-reranker-base":
                self._error(404, 7003, f"Could not route to {self.path}")
            elif key != f"Bearer {TOKEN}":
                self._error(401, 10000, f"Authentication error {key}")
            else:
                rated = [
                    {"id": i, "score": score(body["query"], context["text"])}
                    for i, context in enumerate(body["contexts"])
                ]
                rated.sort(key=lambda item: -item["score"])
                result = {"response": rated[: body.get("top_k", 5)]}
                whole = {"result": result, "success": True, "errors": [], "messages": []}
                self._send(200, json.dumps(whole).encode())

        def _error(self, status: int, code: int, message: str) -> None:
            errors = [{"code": code, "message": message}]
            whole = {"result": None, "success": False, "errors": errors, "messages": []}
            self._send(status, json.dumps(whole).encode())

        def _send(self, status: int, data: bytes) -> None:
            with suppress(ConnectionError):  # a client that did not wait so long
                self.send_response(status)
                if location is not None:
                    self.send_header("location", location)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server_seen = FakeReranker(url=f"http://127.0.0.1:{server.server_port}/client/v4")
    # It looks for its end this often, in seconds.
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server_seen
    finally:
        if held is not None:
            held.set()
        server.shutdown()
        server.server_close()
        thread.join()


def use(monkeypatch: pytest.MonkeyPatch, server: FakeReranker | str) -> None:
    """Send the requests of vecbench to this server, or to this address, not to Cloudflare."""
    url = server if isinstance(server, str) else server.url
    monkeypatch.setattr(relevance, "BGE_RERANKER", replace(relevance.BGE_RERANKER, api_url=url))
