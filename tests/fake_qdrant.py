"""A Qdrant server for tests: real HTTP in front of the client's own in-memory Qdrant."""

import json
import threading
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from qdrant_client import QdrantClient, models


@contextmanager
def serve_qdrant(
    client: QdrantClient,
    *,
    api_key: str | None = None,
    held: threading.Event | None = None,
    loses: Collection[int | str] = (),
    indexed: int | None = None,
    allow_exact: bool | None = None,
    searches: list[dict[str, Any]] | None = None,
    read_limit: bool = False,
    port: int = 0,
) -> Iterator[str]:
    """Serve ``client`` on a local port, by default a free one, and give the URL.

    With ``api_key`` every other key is refused. A read of points waits for ``held``, if given.
    The in-memory Qdrant searches exactly, so a search that is not ``exact`` leaves out the point
    ids in ``loses``, as an HNSW graph can. ``indexed`` is the number of vectors that the server
    says are in its graph, ``allow_exact`` its strict mode, and every search is added to
    ``searches``. With ``read_limit`` it refuses every search, as a server that was read too often.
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
                info = json.loads(client.get_collection(parts[1]).model_dump_json())
                info["indexed_vectors_count"] = indexed or 0
                if allow_exact is not None:
                    strict = {"enabled": True, "search_allow_exact": allow_exact}
                    info["config"]["strict_mode_config"] = strict
                self._result(json.dumps(info))
            elif parts[2:] == ["points", "query", "batch"]:
                if read_limit:
                    error = {"status": {"error": "Rate limiting exceeded: read limit"}}
                    self._send(429, error, {"retry-after": "7"})
                    return
                self._result(json.dumps([self._search(parts[1], s) for s in body["searches"]]))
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

        def _search(self, collection: str, search: dict[str, Any]) -> dict[str, Any]:
            if searches is not None:
                searches.append(search)
            exact = search.get("params", {}).get("exact", False)
            more = {**search, "limit": search["limit"] + len(loses), "params": None}
            request = models.QueryRequest.model_validate(more)
            (found,) = client.query_batch_points(collection, [request])
            kept = [p for p in found.points if exact or p.id not in loses]
            points = [json.loads(p.model_dump_json()) for p in kept[: search["limit"]]]
            return {"points": points}

        def _result(self, result: str) -> None:
            self._send(200, {"result": json.loads(result), "status": "ok", "time": 0.0})

        def _send(self, status: int, body: dict[str, Any], headers: Mapping[str, str] = {}) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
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
