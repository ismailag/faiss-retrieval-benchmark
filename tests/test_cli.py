from pathlib import Path

import pytest

from vecbench.bench import load_result
from vecbench.cli import main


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


def test_bench_rejects_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--preset", "huge", "--out", str(tmp_path / "x.json")])

    assert exit_info.value.code == 2
