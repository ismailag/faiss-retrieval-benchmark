"""A tiny text encoder in the files and the ONNX interface of BGE-M3, for tests.

The real model has 568 MB. This one runs in the same ONNX Runtime and is read by the same
tokenizer library, so the tests cover the code around the model without a download. Its vector
for a text is the sum of one fixed vector per word (``WORD_VECTORS``), which it gives at the
first token only: later tokens get partial sums, so a wrong pooling gives another vector.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from vecbench.embed import MODEL_FILE, TOKENIZER_FILE, EmbeddingModel
from vecbench.sources import PinnedFile

DIM = 8
MAX_TOKENS = 6
WORDS = ("<s>", "</s>", "<unk>", "river", "city", "music", "war", "tree", "ship")
WORD_VECTORS = np.random.default_rng(3).normal(size=(len(WORDS), DIM)).astype(np.float32)


def expected_vector(text: str) -> np.ndarray:
    """The unit vector of a text of at most ``MAX_TOKENS - 2`` words."""
    ids = [0, *(WORDS.index(w) if w in WORDS else 2 for w in text.split()), 1]
    total = WORD_VECTORS[ids].astype(np.float64).sum(axis=0)
    return np.asarray(total / np.linalg.norm(total), dtype=np.float32)


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def _field(number: int, value: int | str | bytes) -> bytes:
    """One protobuf field: a varint for an int, else length-delimited."""
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _tensor(name: str, kind: int, shape: tuple[int, ...], raw: bytes) -> bytes:
    dims = b"".join(_field(1, d) for d in shape)
    return dims + _field(2, kind) + _field(8, name) + _field(9, raw)


def _value(name: str, kind: int, dims: tuple[int | str, ...]) -> bytes:
    shape = b"".join(_field(1, _field(1 if isinstance(d, int) else 2, d)) for d in dims)
    return _field(1, name) + _field(2, _field(1, _field(1, kind) + _field(2, shape)))


def _onnx() -> bytes:
    """Gather one vector per token, then sum from the last token back to the first."""
    float32, int64 = 1, 7
    gather = _field(1, "words") + _field(1, "input_ids") + _field(2, "each") + _field(4, "Gather")
    reverse = _field(1, "reverse") + _field(3, 1) + _field(20, 2)
    cumsum = (
        _field(1, "each")
        + _field(1, "axis")
        + _field(2, "last_hidden_state")
        + _field(4, "CumSum")
        + _field(5, reverse)
    )
    graph = (
        _field(1, gather)
        + _field(1, cumsum)
        + _field(2, "tiny")
        + _field(5, _tensor("words", float32, WORD_VECTORS.shape, WORD_VECTORS.tobytes()))
        + _field(5, _tensor("axis", int64, (), np.int64(1).tobytes()))
        + _field(11, _value("input_ids", int64, ("batch", "tokens")))
        + _field(11, _value("attention_mask", int64, ("batch", "tokens")))
        + _field(12, _value("last_hidden_state", float32, ("batch", "tokens", DIM)))
    )
    return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 17))


def _tokenizer() -> bytes:
    special = [
        {
            "id": i,
            "content": WORDS[i],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i in range(3)
    ]
    sequence = [
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "</s>", "type_id": 0}},
    ]
    spec = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": special,
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": sequence,
            "pair": [*sequence, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {
                w: {"id": w, "ids": [i], "tokens": [w]} for i, w in enumerate(WORDS[:2])
            },
        },
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {word: i for i, word in enumerate(WORDS)},
            "unk_token": "<unk>",
        },
    }
    return json.dumps(spec).encode()


def publish(folder: Path) -> EmbeddingModel:
    """Write the model's files to ``folder`` and pin them there by ``file://`` URL."""
    folder.mkdir(parents=True, exist_ok=True)

    def pinned(name: str, content: bytes) -> PinnedFile:
        path = folder / name
        path.write_bytes(content)
        return PinnedFile(
            url=path.as_uri(),
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
        )

    return EmbeddingModel(
        name="tiny",
        model=pinned(MODEL_FILE, _onnx()),
        tokenizer=pinned(TOKENIZER_FILE, _tokenizer()),
        license="MIT",
        dim=DIM,
        max_tokens=MAX_TOKENS,
    )
