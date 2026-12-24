"""The live test: what the source of a copy itself loses.

A copy is searched with FAISS, so it shows what a fast index can lose, not what the user's own
database does. The live test sends one search to that database, as an app does, and compares the
answer with the right one. Qdrant gives the right answer itself, with an exact search. So a text
that was added or removed after the copy cannot look like a loss.

The address of the source comes from the manifest, so a caller cannot send a search anywhere else.
Nothing is written to the source. Its search is not timed: the network would be part of the time.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np
from numpy.typing import NDArray

from vecbench.databases import Hit, QdrantAddress, search_qdrant
from vecbench.store import Manifest

SAME_SCORE = 1e-6
"""Two scores that differ by a smaller part are equal: the source computes them in float32."""


@dataclass(frozen=True)
class RankedHit(Hit):
    rank: int
    """Its place in the answer that the app gets, from 1."""


@dataclass(frozen=True)
class LiveResult:
    exact: list[Hit]
    """The right texts, best first. Fewer than k when the source holds fewer."""
    lost: list[int | str]
    """Ids of the right texts that the source's search did not find, best first."""
    instead: list[RankedHit]
    """What it gave in their places."""
    n_points: int | None
    """Vectors in the source now, by its own count."""
    n_indexed: int | None
    """How many of them are in its HNSW index. 0: it has none and compares every vector."""


def source_url(manifest: Manifest) -> str | None:
    """The address of the server that a live test of this copy asks. Its key belongs to it."""
    if manifest.source.kind != "qdrant":
        return None
    return QdrantAddress.of(manifest.source.origin).url


def live_host(manifest: Manifest) -> str | None:
    """The host that a live test of this copy asks, or None if its source cannot be searched."""
    url = source_url(manifest)
    return None if url is None else urlsplit(url).netloc


def live_problem(manifest: Manifest) -> str | None:
    """Why a stored dataset has no live test, or None if it has one."""
    if live_host(manifest) is None:
        return f"{manifest.name!r} is not a copy of a Qdrant collection, so it has no live test"
    if manifest.embedding is not None:
        return (
            f"the vectors of {manifest.name!r} were made on this computer, and your database "
            "holds others: the live test works on the copy that they were made from"
        )
    if manifest.text is None:
        return (
            f"{manifest.name!r} holds no texts, and the live test compares texts: connect your "
            "data again and choose the field with the text"
        )
    return None


def compare(exact: Sequence[Hit], found: Sequence[Hit]) -> tuple[list[int | str], list[RankedHit]]:
    """The ids of the exact hits that were not found, and the hits that came in their places.

    A hit with the score of a lost one is as right as that one: which of two equal texts gets the
    last place is chance. Such a pair is neither lost nor instead.
    """
    right, given = {hit.id for hit in exact}, {hit.id for hit in found}
    instead = [
        RankedHit(id=hit.id, score=hit.score, text=hit.text, rank=rank)
        for rank, hit in enumerate(found, start=1)
        if hit.id not in right
    ]
    lost = []
    for hit in exact:
        if hit.id in given:
            continue
        equal = next(
            (i for i in instead if math.isclose(i.score, hit.score, rel_tol=SAME_SCORE)), None
        )
        if equal is None:
            lost.append(hit.id)
        else:
            instead.remove(equal)
    return lost, instead


def live_search(
    manifest: Manifest,
    vector: NDArray[np.float32],
    *,
    k: int,
    hnsw_ef: int | None = None,
    api_key: str | None = None,
) -> LiveResult:
    """Search the source of a copy with one query vector and compare it with the exact answer.

    Raises ``ValueError`` for a copy without a live test and ``SourceError`` when the source gives
    no answer.
    """
    problem = live_problem(manifest)
    if problem is not None or manifest.text is None:
        raise ValueError(problem)
    answer = search_qdrant(
        QdrantAddress.of(manifest.source.origin),
        vector,
        k=k,
        text_field=manifest.text.field,
        hnsw_ef=hnsw_ef,
        api_key=api_key,
    )
    lost, instead = compare(answer.exact, answer.found)
    return LiveResult(
        exact=answer.exact,
        lost=lost,
        instead=instead,
        n_points=answer.n_points,
        n_indexed=answer.n_indexed,
    )
