"""A Qdrant server for tests: real HTTP in front of the client's own in-memory Qdrant."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from qdrant_client import QdrantClient


@contextmanager
def serve_qdrant(
    client: QdrantClient, *, api_key: str | None = None, held: threading.Event | None = None
) -> Iterator[str]:
    """Serve ``client`` on a free local port and give the URL.

    With ``api_key`` every other key is refused. A read of points waits for ``held``, if given.
    """

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer(None)

        def do_POST(self) -> None:
            size = int(self.headers["content-length"])
            self._answer(json.loads(self.rfile.read(size)))

        def _answer(self, body: dict[str, Any] | None) -> None:
            if api_key is not None and self.headers.get("api-key") != api_key:
                self._send(401, {"status": {"error": "wrong key " + str(self.headers["api-key"])}})
                return
            parts = self.path.split("?")[0].strip("/").split("/")
            if parts == [""]:
                self._send(200, {"title": "qdrant", "version": "1.20.0"})
            elif parts == ["collections"]:
                self._result(client.get_collections().model_dump_json())
            elif not client.collection_exists(parts[1]):
                self._send(404, {"status": {"error": f"Collection `{parts[1]}` doesn't exist!"}})
            elif body is None:
                self._result(client.get_collection(parts[1]).model_dump_json())
            else:
                if held is not None:
                    held.wait()
                points, following = client.scroll(
                    parts[1],
                    limit=body["limit"],
                    offset=body.get("offset"),
                    with_payload=body.get("with_payload", True),
                    with_vectors=body.get("with_vector", False),
                )
                page = {
                    "points": [json.loads(p.model_dump_json()) for p in points],
                    "next_page_offset": following,
                }
                self._result(json.dumps(page))

        def _result(self, result: str) -> None:
            self._send(200, {"result": json.loads(result), "status": "ok", "time": 0.0})

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        if held is not None:
            held.set()
        server.shutdown()
        server.server_close()
        thread.join()
