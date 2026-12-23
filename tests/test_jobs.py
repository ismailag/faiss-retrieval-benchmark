"""Jobs: one ``vecbench`` command at a time in its own process, with progress and a stop."""

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from vecbench.jobs import Job, JobRunner, JobRunningError

WAIT_S = 60
"""Far above what any of these commands needs: a test fails here instead of hanging."""


def finished(runner: JobRunner, job: Job) -> Job:
    """The job after its process ended."""
    deadline = time.monotonic() + WAIT_S
    while (now := runner.get(job.id)).status == "running":
        assert time.monotonic() < deadline, f"still running: {now.message}"
        time.sleep(0.02)
    return now


def saying(runner: JobRunner, job: Job, message: str) -> Job:
    """The job once it reports ``message``."""
    deadline = time.monotonic() + WAIT_S
    while (now := runner.get(job.id)).message != message:
        assert time.monotonic() < deadline, f"last message: {now.message}"
        assert now.status == "running", now.message
        time.sleep(0.02)
    return now


@pytest.fixture
def python() -> Iterator[JobRunner]:
    """A runner whose command is ``python -c``: the first argument is the program."""
    runner = JobRunner(command=[sys.executable, "-c"])
    yield runner
    runner.close()


WAITING = """
import sys, time
print("[12:00:00] waiting", file=sys.stderr, flush=True)
time.sleep(600)
"""


def test_a_job_reports_its_progress_and_then_its_summary(python: JobRunner) -> None:
    program = """
import sys
print("[12:00:00] read 10 points", file=sys.stderr)
print("imported mine")
"""
    job = python.start(kind="import", dataset="mine", args=[program])
    done = finished(python, job)

    assert (job.kind, job.dataset, job.status, job.finished_at) == (
        "import",
        "mine",
        "running",
        None,
    )
    assert (done.id, done.status, done.message) == (job.id, "succeeded", "imported mine")
    assert done.finished_at is not None
    assert done.finished_at >= job.started_at


def test_a_job_shows_its_progress_while_it_runs(python: JobRunner) -> None:
    job = python.start(kind="import", dataset="mine", args=[WAITING])

    assert saying(python, job, "waiting").status == "running"


@pytest.mark.parametrize(
    ("program", "message"),
    [
        (
            'import sys; print("a warning", file=sys.stderr); sys.exit("cannot import: no key")',
            "cannot import: no key",
        ),
        ('raise RuntimeError("broken")', "RuntimeError: broken"),
        ("import sys; sys.exit(3)", "the command ended with code 3"),
    ],
    ids=["its own message", "a crash", "no message"],
)
def test_a_failed_job_says_why(python: JobRunner, program: str, message: str) -> None:
    done = finished(python, python.start(kind="import", dataset="mine", args=[program]))

    assert (done.status, done.message) == ("failed", message)


def test_only_one_job_runs_at_a_time(python: JobRunner) -> None:
    first = python.start(kind="import", dataset="mine", args=[WAITING])

    with pytest.raises(JobRunningError, match="'mine'"):
        python.start(kind="advice", dataset="other", args=["pass"])
    python.cancel(first.id)

    second = python.start(kind="advice", dataset="other", args=["pass"])
    assert finished(python, second).status == "succeeded"
    assert python.get(first.id).status == "cancelled"


def test_a_cancelled_job_ends_before_the_answer(python: JobRunner) -> None:
    job = python.start(kind="import", dataset="mine", args=[WAITING])
    saying(python, job, "waiting")

    stopped = python.cancel(job.id)

    assert stopped.status == "cancelled"
    assert stopped.finished_at is not None
    assert python.running() is None


def test_a_job_that_ignores_the_stop_is_killed() -> None:
    runner = JobRunner(command=[sys.executable, "-c"], stop_grace_s=0.2)
    program = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)" + WAITING
    job = runner.start(kind="import", dataset="mine", args=[program])
    saying(runner, job, "waiting")

    assert runner.cancel(job.id).status == "cancelled"


def test_cancel_leaves_a_finished_job_as_it_is(python: JobRunner) -> None:
    job = finished(python, python.start(kind="import", dataset="mine", args=["print('done')"]))

    assert python.cancel(job.id) == job


def test_close_stops_the_running_job(python: JobRunner) -> None:
    job = python.start(kind="import", dataset="mine", args=[WAITING])

    python.close()

    assert python.get(job.id).status == "cancelled"


def test_an_unknown_job_is_a_key_error(python: JobRunner) -> None:
    with pytest.raises(KeyError):
        python.get("absent")
    with pytest.raises(KeyError):
        python.cancel("absent")


def test_a_secret_reaches_the_process_by_its_environment_only(python: JobRunner) -> None:
    program = """
import os, sys
key = os.environ["A_KEY"]
print(key[::-1], key in " ".join(sys.orig_argv))
"""
    job = python.start(kind="import", dataset="mine", args=[program], secrets={"A_KEY": "s3cret"})
    done = finished(python, job)

    assert done.message == "terc3s False"
    assert "s3cret" not in repr(job)


def test_a_cancelled_import_leaves_no_dataset(tmp_path: Path) -> None:
    np.save(tmp_path / "vectors.npy", np.random.default_rng(0).standard_normal((50, 4)))
    data = tmp_path / "data"
    # The real command, which stops for a long time in the middle of writing the dataset.
    program = f"""
import runpy, sys, time
import numpy as np
save = np.save
def slow_save(path, *args, **kwargs):
    save(path, *args, **kwargs)
    print("[12:00:00] half written", file=sys.stderr, flush=True)
    time.sleep(600)
np.save = slow_save
sys.argv = ["vecbench", "data", "import", "file", {str(tmp_path / "vectors.npy")!r},
            "--name=mine", "--data-dir", {str(data)!r}]
runpy.run_module("vecbench.cli", run_name="__main__")
"""
    runner = JobRunner(command=[sys.executable, "-c"])
    job = runner.start(kind="import", dataset="mine", args=[program])
    saying(runner, job, "half written")
    assert list(data.iterdir()), "the import has a half-written folder at this point"

    assert runner.cancel(job.id).status == "cancelled"

    assert list(data.iterdir()) == []


def test_the_default_command_is_vecbench() -> None:
    runner = JobRunner()
    done = finished(runner, runner.start(kind="advice", dataset="x", args=["advise", "--help"]))

    assert done.status == "succeeded"
    assert "usage: vecbench advise" in done.message
