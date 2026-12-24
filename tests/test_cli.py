import json
import os
import signal
import socket
import subprocess
from http.client import HTTPConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vecbench.bench import PRESETS, run_benchmark
from vecbench.cli import main
from vecbench.datasets import make_dataset
from vecbench.report import block_markers
from vecbench.results import BenchmarkResult, Publication, load_result
from vecbench.store import Manifest, Source, write_dataset

RESULTS_PAGE = Path("docs/benchmarks.md")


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


def test_bench_with_report_writes_result_charts_and_the_results_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    start, end = block_markers("smoke")
    RESULTS_PAGE.parent.mkdir()
    RESULTS_PAGE.write_text(f"# Demo\n\n{start}\n{end}\n")

    assert main(["bench", "--preset", "smoke", "--report"]) == 0

    # An unpublished preset never overwrites a published result.
    assert load_result(Path("results/smoke.json")).config.preset == "smoke"
    assert not Path("results/benchmark.json").exists()
    assert Path("docs/charts/smoke/recall_latency-light.svg").exists()
    assert "the fastest HNSW setting" in RESULTS_PAGE.read_text()


def test_report_renders_from_an_existing_result(tmp_path: Path) -> None:
    out = tmp_path / "benchmark.json"
    page = tmp_path / "benchmarks.md"
    page.write_text("{}\n{}\n".format(*block_markers("smoke")))
    assert main(["bench", "--preset", "smoke", "--out", str(out)]) == 0

    code = main(
        ["report", "--result", str(out), "--charts", str(tmp_path / "c"), "--page", str(page)]
    )

    assert code == 0
    assert (tmp_path / "c" / "build_cost-dark.svg").exists()
    assert "Flat (exact)" in page.read_text()


def test_report_without_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["report", "--result", str(tmp_path / "missing.json")])

    assert code == 2
    assert "vecbench bench" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [b'{"schema_version": 2}', b"not json", b"\xff\xfe\x00 binary"],
    ids=["old-schema", "not-json", "not-utf8"],
)
def test_report_on_an_invalid_result_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes
) -> None:
    path = tmp_path / "benchmark.json"
    path.write_bytes(content)

    code = main(["report", "--result", str(path)])

    assert code == 2
    err = capsys.readouterr().err
    assert f"invalid result file {path}" in err
    assert "vecbench bench" in err


def test_report_on_an_unreadable_result_path_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "benchmark.json"
    path.mkdir()

    assert main(["report", "--result", str(path)]) == 2
    assert f"invalid result file {path}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [b'{"schema_version": 2}', b"not json", b"\xff\xfe\x00 binary"],
    ids=["old-schema", "not-json", "not-utf8"],
)
def test_report_without_arguments_on_an_invalid_published_result_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: bytes,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "glove-100.json").write_bytes(content)

    assert main(["report"]) == 2
    err = capsys.readouterr().err
    assert "invalid result file results/glove-100.json" in err
    assert "vecbench bench --published" in err


def test_report_without_arguments_rejects_a_result_of_another_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["bench", "--preset", "smoke", "--out", "results/glove-100.json"]) == 0

    assert main(["report"]) == 2
    assert "holds preset 'smoke'" in capsys.readouterr().err


def test_bench_reports_a_result_file_it_cannot_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("")

    code = main(["bench", "--preset", "smoke", "--out", str(blocker / "smoke.json")])

    assert code == 2
    assert "cannot write the result" in capsys.readouterr().err


def test_report_reports_charts_it_cannot_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "smoke.json"
    page = tmp_path / "benchmarks.md"
    page.write_text("{}\n{}\n".format(*block_markers("smoke")))
    assert main(["bench", "--preset", "smoke", "--out", str(out)]) == 0
    blocker = tmp_path / "a-file"
    blocker.write_text("")

    code = main(
        ["report", "--result", str(out), "--charts", str(blocker / "c"), "--page", str(page)]
    )

    assert code == 2
    assert "cannot update the report" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change", [["--runs", "6"], ["--dataset", "other"]], ids=["runs", "dataset"]
)
def test_bench_does_not_overwrite_a_published_result_with_a_changed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["bench", "--preset", "full", *change]) == 2
    assert "--out" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_openapi_prints_the_api_schema(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["openapi"]) == 0

    schema = json.loads(capsys.readouterr().out)
    assert "/api/playground/search" in schema["paths"]


def test_openapi_writes_a_file(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"

    assert main(["openapi", "--out", str(out)]) == 0
    assert "/api/benchmarks/{name}" in json.loads(out.read_text())["paths"]


def test_serve_listens_on_localhost_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: calls.append(kwargs))

    assert main(["serve"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8000}]


def test_serve_opens_the_page_once_the_server_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    opened: list[tuple[str, int]] = []

    def browser(url: str) -> bool:
        address = urlsplit(url)
        connection = HTTPConnection(str(address.hostname), address.port, timeout=10)
        connection.request("GET", "/api/health")
        opened.append((url, connection.getresponse().status))
        connection.close()
        os.kill(os.getpid(), signal.SIGINT)  # Ctrl+C, which ends the server
        return True

    monkeypatch.setattr("webbrowser.open", browser)

    assert main(["serve", "--open", "--port", str(port), "--data-dir", str(tmp_path)]) == 0

    assert opened == [(f"http://127.0.0.1:{port}", 200)]


def test_serve_gives_the_playground_the_data_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vectors = make_dataset(n_base=200, n_queries=5, dim=4, n_clusters=2, spread=0.5, seed=0)
    source = Source(kind="file", origin="unit test", public=False)
    write_dataset(tmp_path, "served", vectors.base, vectors.queries, source=source)
    apps: list[Any] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: apps.append(app))

    assert main(["serve", "--data-dir", str(tmp_path)]) == 0
    client = TestClient(apps[0], base_url="http://127.0.0.1:8000")
    listed = client.get("/api/playground/datasets").json()
    assert [d["name"] for d in listed] == ["served"]


@pytest.mark.parametrize(
    ("listen", "asked", "status"),
    [
        ("127.0.0.1", "127.0.0.1:8000", 200),
        ("127.0.0.1", "localhost:5173", 200),
        ("::1", "[::1]:8000", 200),
        ("127.0.0.1", "attacker.example", 400),
        ("localhost", "attacker.example:8000", 400),
        # Beyond this machine, the names it is reached by are not known.
        ("0.0.0.0", "my-server.example", 200),
    ],
)
def test_serve_on_this_machine_answers_only_local_host_names(
    monkeypatch: pytest.MonkeyPatch, listen: str, asked: str, status: int
) -> None:
    """A web page can point its own name at 127.0.0.1 (DNS rebinding) to read a local API."""
    apps: list[Any] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: apps.append(app))

    assert main(["serve", "--host", listen]) == 0

    assert TestClient(apps[0], base_url=f"http://{asked}").get("/api/health").status_code == status


@pytest.mark.parametrize(
    ("host", "warned"),
    [
        ("127.0.0.1", False),
        ("localhost", False),
        ("::1", False),
        ("0.0.0.0", True),
        ("example.org", True),
    ],
)
def test_serve_warns_when_it_listens_beyond_this_machine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], host: str, warned: bool
) -> None:
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: None)

    assert main(["serve", "--host", host]) == 0
    assert ("no authentication" in capsys.readouterr().err) == warned


@pytest.mark.parametrize(("host", "status"), [("127.0.0.1", 404), ("0.0.0.0", 403)])
def test_serve_changes_data_only_for_this_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str, status: int
) -> None:
    apps: list[Any] = []
    monkeypatch.setattr("vecbench.cli.uvicorn.run", lambda app, **kwargs: apps.append(app))

    assert main(["serve", "--host", host, "--data-dir", str(tmp_path)]) == 0
    client = TestClient(apps[0], base_url="http://127.0.0.1:8000")

    # 404: allowed, but there is no such job.
    assert client.get("/api/jobs/absent").status_code == status


def test_bench_rejects_unknown_preset(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["bench", "--preset", "huge", "--out", str(tmp_path / "x.json")])

    assert exit_info.value.code == 2


def _store(root: Path, name: str) -> Manifest:
    # Enough vectors for the smoke preset's 64 IVF lists (FAISS asks for 39 per list).
    data = make_dataset(n_base=2_600, n_queries=40, dim=6, n_clusters=4, spread=0.5, seed=5)
    source = Source(kind="file", origin="unit test", public=False)
    return write_dataset(root, name, data.base, data.queries, source=source)


def test_bench_runs_a_preset_on_a_stored_dataset(tmp_path: Path) -> None:
    manifest = _store(tmp_path / "data", "tiny")
    out = tmp_path / "tiny.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "tiny",
            "--data-dir",
            str(tmp_path / "data"),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    result = load_result(out)
    assert result.config.dataset.kind == "stored"
    assert result.dataset.sha256 == manifest.sha256
    assert (result.dataset.n_base, result.dataset.n_queries, result.dataset.dim) == (2_600, 40, 6)


def test_bench_on_a_missing_dataset_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "x.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "absent",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert code == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "no stored dataset 'absent'" in err
    assert "vecbench data import" in err


def test_bench_on_a_changed_dataset_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(tmp_path, "edited")
    np.save(tmp_path / "edited" / "queries.npy", np.ones((40, 6), dtype=np.float32))
    out = tmp_path / "x.json"

    code = main(
        [
            "bench",
            "--preset",
            "smoke",
            "--dataset",
            "edited",
            "--data-dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )

    assert code == 2
    assert not out.exists()
    assert "changed after the import" in capsys.readouterr().err


def test_bench_published_runs_and_reports_every_published_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    monkeypatch.setattr("vecbench.results.PUBLICATIONS", publications)
    markers = [m for preset in ("smoke-b", "smoke") for m in block_markers(preset)]
    RESULTS_PAGE.parent.mkdir()
    RESULTS_PAGE.write_text("\n".join(markers) + "\n")

    assert main(["bench", "--published", "--report"]) == 0

    assert load_result(Path("results/b.json")).config.preset == "smoke-b"
    assert load_result(Path("results/benchmark.json")).config.preset == "smoke"
    assert Path("docs/charts/b/build_cost-dark.svg").exists()
    assert Path("docs/charts/build_cost-dark.svg").exists()
    page = RESULTS_PAGE.read_text()
    assert "from the `smoke-b` benchmark result" in page
    assert "from the `smoke` benchmark result" in page

    RESULTS_PAGE.write_text("\n".join(markers) + "\n")
    assert main(["report"]) == 0
    assert RESULTS_PAGE.read_text() == page


def test_bench_published_writes_reports_only_after_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A report rewrites the results page; a run that started after it would record the tree as
    # dirty.
    monkeypatch.chdir(tmp_path)
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    monkeypatch.setattr("vecbench.results.PUBLICATIONS", publications)
    original = "\n".join(m for preset in ("smoke-b", "smoke") for m in block_markers(preset))
    RESULTS_PAGE.parent.mkdir()
    RESULTS_PAGE.write_text(original + "\n")
    seen_at_start: list[str] = []

    def recording_run(*args: Any, **kwargs: Any) -> BenchmarkResult:
        seen_at_start.append(RESULTS_PAGE.read_text())
        return run_benchmark(*args, **kwargs)

    monkeypatch.setattr("vecbench.cli.run_benchmark", recording_run)

    assert main(["bench", "--published", "--report"]) == 0

    assert seen_at_start == [original + "\n"] * 2
    assert RESULTS_PAGE.read_text() != original + "\n"


def test_bench_published_records_the_tree_as_it_was_before_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each published run writes its result file, which git tracks; the next run must not
    # record that file as an uncommitted change to the code it ran.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    other = PRESETS["smoke"].model_copy(update={"preset": "smoke-b"})
    monkeypatch.setitem(PRESETS, "smoke-b", other)
    publications = (
        Publication(preset="smoke-b", result_file="b.json", charts=Path("docs/charts/b")),
        Publication(preset="smoke", result_file="benchmark.json", charts=Path("docs/charts")),
    )
    monkeypatch.setattr("vecbench.cli.PUBLICATIONS", publications)
    monkeypatch.setattr("vecbench.results.PUBLICATIONS", publications)
    Path("results").mkdir()
    for name in ("b.json", "benchmark.json"):
        (Path("results") / name).write_text("{}\n")

    def git(*args: str) -> str:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        done = subprocess.run(["git", *identity, *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()

    git("init", "-q")
    git("add", "results/b.json", "results/benchmark.json")
    git("commit", "-q", "-m", "published results")
    head = git("rev-parse", "HEAD")

    assert main(["bench", "--published"]) == 0

    for name in ("b.json", "benchmark.json"):
        environment = load_result(Path("results") / name).environment
        assert (environment.git_commit, environment.git_dirty) == (head, False)


@pytest.mark.parametrize("extra", [["--out", "x.json"], ["--charts", "c"], ["--dataset", "d"]])
def test_bench_published_rejects_a_single_output(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", "--published", *extra]) == 2
    assert "--published" in capsys.readouterr().err


def test_report_without_arguments_needs_the_published_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["report"]) == 2
    assert "vecbench bench --published" in capsys.readouterr().err
