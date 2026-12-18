import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from vecbench.results import (
    PUBLICATIONS,
    BenchmarkResult,
    Publication,
    load_published,
    load_result,
    write_result,
)

# --- result file ---------------------------------------------------------------------------


@pytest.mark.parametrize("publication", PUBLICATIONS, ids=lambda p: p.preset)
def test_committed_published_results_match_the_current_schema(publication: Publication) -> None:
    result = load_published(Path(__file__).parents[1] / "results", publication)

    assert result.config.preset == publication.preset


def test_write_and_load_round_trip(result: BenchmarkResult, tmp_path: Path) -> None:
    path = tmp_path / "out" / "benchmark.json"

    write_result(result, path)

    assert load_result(path) == result
    assert [p.name for p in path.parent.iterdir()] == ["benchmark.json"]


@pytest.mark.parametrize("version", [1, 2])
def test_load_rejects_older_schema_versions(
    result: BenchmarkResult, tmp_path: Path, version: int
) -> None:
    path = tmp_path / "benchmark.json"
    data = json.loads(result.model_dump_json())
    data["schema_version"] = version
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match="schema_version"):
        load_result(path)


@pytest.mark.parametrize(
    ("index", "changes", "message"),
    [
        (0, {"kind": "ivf"}, "build parameters"),
        (1, {"ivf": {"nlist": 4}}, "build parameters"),
        (3, {"train_seconds": None}, "train_seconds"),
        (0, {"train_seconds": {"median": 1, "min": 1, "max": 1, "values": [1]}}, "train_seconds"),
        (3, {"searches": [{"ef_search": 5}]}, "search parameter"),
        (1, {"searches": [{"nprobe": 1}]}, "search parameter"),
    ],
    ids=[
        "flat-as-ivf",
        "hnsw-with-ivf",
        "ivf-without-training",
        "flat-with-training",
        "ivf-with-ef-search",
        "hnsw-with-nprobe",
    ],
)
def test_load_rejects_parameters_that_do_not_match_the_index_kind(
    result: BenchmarkResult, tmp_path: Path, index: int, changes: dict[str, Any], message: str
) -> None:
    data = json.loads(result.model_dump_json())
    target = data["indexes"][index]
    for key, value in changes.items():
        if key == "searches":
            target["searches"][0].update(value[0])
        else:
            target[key] = value
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match=message):
        load_result(path)


def test_load_rejects_a_result_without_exactly_one_flat_index(
    result: BenchmarkResult, tmp_path: Path
) -> None:
    data = json.loads(result.model_dump_json())
    data["indexes"] = [i for i in data["indexes"] if i["kind"] != "flat"]
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValidationError, match="exactly one flat"):
        load_result(path)
