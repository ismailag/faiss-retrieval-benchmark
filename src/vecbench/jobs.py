"""Long work for the web app: one ``vecbench`` command at a time, in a process of its own.

An import or a benchmark takes minutes. The server starts the same command that a user would type
and reads what it prints, so there is one way to do each task. The process gives its memory back
when it ends, can be stopped at any time, and leaves the server free to answer.
"""

import dataclasses
import os
import re
import secrets as tokens
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

JobKind = Literal["import", "advice", "model_check", "embedding"]
JobStatus = Literal["running", "succeeded", "failed", "cancelled"]

# -P: a file in the current folder never replaces a module of the command.
VECBENCH = (sys.executable, "-P", "-m", "vecbench.cli")
STOP_GRACE_S = 10.0
"""Time for a stopped command to remove its half-written files, before it is killed."""
KEPT_JOBS = 10
"""Finished jobs whose result can still be asked for."""
_PROGRESS = re.compile(r"\[\d\d:\d\d:\d\d\] (.+)")
"""A progress line of the command line (``cli._progress``)."""


class JobRunningError(RuntimeError):
    """Another job runs: one at a time, because they share the processor and the memory."""


@dataclass(frozen=True)
class Job:
    """One command and how far it is."""

    id: str
    kind: JobKind
    dataset: str
    """The stored dataset that the command writes or measures."""
    status: JobStatus
    message: str
    """The last progress while it runs; then its summary, or why it failed."""
    started_at: datetime
    finished_at: datetime | None = None


class _Run:
    """The process of a job. ``job`` is replaced, never changed, so any thread can read it."""

    def __init__(self, job: Job, process: "subprocess.Popen[str]") -> None:
        self.job = job
        self.process = process
        self.stopped = False
        self.watcher = threading.Thread(target=self._watch, name=f"job-{job.id}", daemon=True)
        self.watcher.start()

    def _watch(self) -> None:
        """Follow the output of the process until it ends, then set the result."""
        stdout, stderr = self.process.stdout, self.process.stderr
        if stdout is None or stderr is None:
            raise RuntimeError("the process of a job needs pipes")
        last = ""
        for line in stderr:
            if not line.strip():
                continue
            last = line.strip()
            if progress := _PROGRESS.fullmatch(last):
                self.job = dataclasses.replace(self.job, message=progress[1])
        summary = stdout.read().strip()
        code = self.process.wait()
        status: JobStatus
        if code == 0:
            status, message = "succeeded", summary
        elif self.stopped:
            status, message = "cancelled", "stopped"
        else:
            # The command prints the reason of a failure last, and so does a crash.
            status, message = "failed", last or f"the command ended with code {code}"
        self.job = dataclasses.replace(
            self.job, status=status, message=message, finished_at=datetime.now(UTC)
        )

    def stop(self, grace_s: float) -> None:
        self.stopped = True
        self.process.terminate()
        self.watcher.join(grace_s)
        if self.watcher.is_alive():
            self.process.kill()
            self.watcher.join()


class JobRunner:
    """Starts jobs, one at a time, and remembers the last ones."""

    def __init__(
        self, *, command: Sequence[str] = VECBENCH, stop_grace_s: float = STOP_GRACE_S
    ) -> None:
        self._command = tuple(command)
        self._stop_grace_s = stop_grace_s
        self._runs: dict[str, _Run] = {}
        self._starting = threading.Lock()

    def jobs(self) -> list[Job]:
        """The remembered jobs, oldest first."""
        return [run.job for run in list(self._runs.values())]

    def running(self) -> Job | None:
        """The job that runs now."""
        return next((job for job in self.jobs() if job.status == "running"), None)

    def start(
        self,
        *,
        kind: JobKind,
        dataset: str,
        args: Sequence[str],
        secrets: Mapping[str, str] | None = None,
    ) -> Job:
        """Run the command with ``args``. Raises ``JobRunningError`` while another job runs.

        ``secrets`` are environment variables of the new process. A command line is visible to
        every user of the computer, so a key must never be in ``args``.
        """
        with self._starting:
            if busy := self.running():
                raise JobRunningError(
                    f"a job on {busy.dataset!r} is running: wait for its end or stop it"
                )
            job = Job(
                id=tokens.token_hex(8),
                kind=kind,
                dataset=dataset,
                status="running",
                message="starting",
                started_at=datetime.now(UTC),
            )
            process = subprocess.Popen(
                [*self._command, *args],
                env={**os.environ, **(secrets or {})},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
            )
            kept = list(self._runs.items())[-(KEPT_JOBS - 1) :]
            self._runs = {**dict(kept), job.id: _Run(job, process)}
            return job

    def get(self, job_id: str) -> Job:
        """The job as it is now. Raises ``KeyError`` for an unknown or forgotten job."""
        return self._runs[job_id].job

    def cancel(self, job_id: str) -> Job:
        """Stop a job and wait for its end. A finished job stays as it is."""
        run = self._runs[job_id]
        if run.job.status == "running":
            run.stop(self._stop_grace_s)
        return run.job

    def close(self) -> None:
        """Stop the running job, if there is one."""
        if job := self.running():
            self.cancel(job.id)
