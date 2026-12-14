import json
from pathlib import Path
from typing import Any

import pytest

from vecbench.bench import load_result
from vecbench.cli import main
from vecbench.report import BLOCK_END, BLOCK_START


def test_bench_smoke_writes_a_valid_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "results" / "benchmark.json"

    code = main(["bench", "--preset", "smoke", "--out", str(out)])

    assert code == 0
    result = load_result(out)
    assert result.config.preset == "smoke"
    assert result.config.runs == 5
    assert str(out) in capsys.readouterr().out


def test_bench_runs_override_is_applied(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.json"

    assert main(["bench", "--preset", "smoke", "--runs", "6", "--out", str(out)]) == 0
    assert load_result(out).config.runs == 6


def test_bench_rejects_fewer_than_five_runs_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "benchmark.json"

    code = main(["bench", "--preset", "smoke", "--runs", "3", "--out", str(out)])

    assert code == 2
    assert not out.exists()
    assert "runs" in capsys.readouterr().err


def test_bench_with_report_writes_result_charts_and_readme_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("README.md").write_text(f"# Demo\n\n{BLOCK_START}\n{BLOCK_END}\n")

    assert main(["bench", "--preset", "smoke", "--report"]) == 0

    assert load_result(Path("results/benchmark.json")).config.preset == "smoke"
    assert Path("docs/charts/recall_latency-light.svg").exists()
    assert "the fastest HNSW setting" in Path("README.md").read_text()


def test_report_renders_from_an_existing_result(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.json"
    readme = tmp_path / "README.md"
    readme.write_text(f"{BLOCK_START}\n{BLOCK_END}\n")
    assert main(["bench", "--preset", "smoke", "--out", str(out)]) == 0

    code = main(
        ["report", "--result", str(out), "--charts", str(tmp_path / "c"), "--readme", str(readme)]
    )

    assert code == 0
    assert (tmp_path / "c" / "build_cost-dark.svg").exists()
    assert "Flat (exact)" in readme.read_text()


def test_report_without_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["report", "--result", str(tmp_path / "missing.json")])

    assert code == 2
    assert "vecbench bench" in capsys.readouterr().err


def test_openapi_prints_the_api_schema(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["openapi"]) == 0

    schema = json.loads(capsys.readouterr().out)
    assert "/api/playground/search" in schema["paths"]


def test_openapi_writes_a_file(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"

    assert main(["openapi", "--out", str(out)]) == 0
    assert "/api/benchmark" in json.loads(out.read_text())["paths"]


def test_serve_listens_on_localhost_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: calls.append(kwargs))

    assert main(["serve"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8000}]


def test_bench_rejects_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--preset", "huge", "--out", str(tmp_path / "x.json")])

    assert exit_info.value.code == 2
