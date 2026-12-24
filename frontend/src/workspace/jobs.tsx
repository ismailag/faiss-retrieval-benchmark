import { type ReactNode, useCallback, useEffect, useState } from "react";
import { ApiError, type Job, type NewJob, api } from "../api";

const POLL_MS = 1_000;

/**
 * Ask for `job` every second and report each answer, until it has ended. An answer that does not
 * come is asked for again: the job runs on without this page. Returns a function that stops asking.
 */
export function followJob(job: Job, onChange: (job: Job) => void): () => void {
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout>;
  const look = async () => {
    let now = job;
    try {
      now = await api.job(job.id, controller.signal);
    } catch (error) {
      // The server remembers its last jobs, so it is not the server that started this one.
      if (error instanceof ApiError && error.status === 404) {
        now = { ...job, status: "failed", message: "the server was restarted, and that ended the job" };
      }
    }
    if (controller.signal.aborted) return;
    if (now !== job) onChange(now);
    if (now.status === "running") timer = setTimeout(look, POLL_MS);
  };
  timer = setTimeout(look, POLL_MS);
  return () => {
    clearTimeout(timer);
    controller.abort();
  };
}

export interface Jobs {
  /** The job that runs, or the last one until the user closes its message. */
  job: Job | null;
  /** A job runs, and the server takes no other one. */
  busy: boolean;
  stopping: boolean;
  /** How many jobs have ended: what the server holds may have changed with each. */
  ended: number;
  start: (body: NewJob) => Promise<Job>;
  stop: () => void;
  dismiss: () => void;
}

export function useJobs(): Jobs {
  const [job, setJob] = useState<Job | null>(null);
  const [ended, setEnded] = useState(0);
  const [stopping, setStopping] = useState(false);
  const running = job?.status === "running" ? job : null;

  const update = useCallback((now: Job) => {
    setJob(now);
    if (now.status === "running") return;
    setStopping(false);
    setEnded((n) => n + 1);
  }, []);

  // A page that was reloaded finds the job that runs. A server on a network lists none.
  useEffect(() => {
    api.jobs().then(
      (jobs) => setJob((current) => current ?? jobs.find((j) => j.status === "running") ?? null),
      () => {},
    );
  }, []);

  useEffect(() => {
    if (running) return followJob(running, update);
    // One follower for each job: it reports every change of it.
  }, [running?.id, update]);

  return {
    job,
    busy: running !== null,
    stopping,
    ended,
    start: async (body) => {
      const started = await api.startJob(body);
      setJob(started);
      return started;
    },
    stop: () => {
      if (!running) return;
      setStopping(true);
      // The answer comes when the process has ended. Without one, the follower tells the end.
      api.stopJob(running.id).then(update, () => setStopping(false));
    },
    dismiss: () => setJob(null),
  };
}

/** A button that starts a job. It waits while another one runs, and says why a job did not start. */
export function StartJob({
  jobs,
  body,
  disabled = false,
  onStart,
  children,
}: {
  jobs: Jobs;
  body: () => NewJob;
  disabled?: boolean;
  onStart?: (job: Job) => void;
  children: ReactNode;
}) {
  const [error, setError] = useState<string>();
  const start = () =>
    jobs.start(body()).then(
      (job) => {
        setError(undefined);
        onStart?.(job);
      },
      (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)),
    );
  return (
    <div className="start-job">
      <button type="button" className="button" disabled={disabled || jobs.busy} onClick={start}>
        {children}
      </button>
      {jobs.busy && <span className="note">A job is running. Wait for its end, or stop it above.</span>}
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
