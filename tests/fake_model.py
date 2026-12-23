"""An OpenAI-style embedding server for tests: real HTTP in front of a function."""

import json
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import tiny_model

Vector = Sequence[float]


@dataclass
class FakeModel:
    """A running server and what it received."""

    url: str
    """Its base address, as a user would type it."""
    texts: list[str] = field(default_factory=list)
    """Every text it was asked to embed, in order."""
    keys: list[str | None] = field(default_factory=list)
    """The Authorization header of each request."""


def tiny_vector(text: str) -> Vector:
    """The vector of the tiny BGE-M3 stand-in."""
    return [float(v) for v in tiny_model.expected_vector(text)]


@contextmanager
def serve_model(
    vector: Callable[[str], Vector] = tiny_vector,
    *,
    api_key: str | None = None,
    answer: tuple[int, bytes] | None = None,
    location: str | None = None,
    held: threading.Event | None = None,
    port: int = 0,
) -> Iterator[FakeModel]:
    """Serve ``vector`` as the model ``tiny`` on a local port, by default a free one.

    With ``api_key`` every other key is refused. ``answer`` replaces every answer, ``location``
    makes it a redirect, and a request waits for ``held``, if given.
    """

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            """What a client sends that follows a redirect."""
            model.keys.append(self.headers.get("authorization"))
            self._error(405, "POST only")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            key = self.headers.get("authorization")
            model.keys.append(key)
            model.texts.extend(body["input"])
            if held is not None:
                held.wait()
            if answer is not None:
                self._send(*answer)
            elif api_key is not None and key != f"Bearer {api_key}":
                self._error(401, f"wrong key {key}")
            elif self.path != "/v1/embeddings":
                self._error(404, f"no route {self.path}")
            elif body["model"] != "tiny":
                self._error(404, f"model {body['model']} not found")
            else:
                found: list[Any] = [
                    {"object": "embedding", "index": i, "embedding": list(vector(text))}
                    for i, text in enumerate(body["input"])
                ]
                # The order is not promised, so the client must read the index.
                self._send(200, json.dumps({"object": "list", "data": found[::-1]}).encode())

        def _error(self, status: int, message: str) -> None:
            self._send(status, json.dumps({"error": {"message": message}}).encode())

        def _send(self, status: int, data: bytes) -> None:
            self.send_response(status)
            if location is not None:
                self.send_header("location", location)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    model = FakeModel(url=f"http://127.0.0.1:{server.server_port}/v1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield model
    finally:
        if held is not None:
            held.set()
        server.shutdown()
        server.server_close()
        thread.join()
