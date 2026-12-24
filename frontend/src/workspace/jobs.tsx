import { type ReactNode, useCallback, useEffect, useState } from "react";
import { ApiError, type Job, type NewJob, api } from "../api";
import { Waiting } from "../waiting";
import { JobProgress } from "./JobProgress";

const POLL_MS = 1_000;
/** A server that needs longer than this for one short answer counts as silent. */
const ANSWER_MS = 10_000;

/**
 * Ask for `job` every second and report each answer, until it has ended. An answer that does not
 * come is asked for again: the job runs on without this page. `onAnswered` hears each time whether
 * the server answered. Returns a function that stops asking.
 */
export function followJob(
  job: Job,
  onChange: (job: Job) => void,
  onAnswered: (answered: boolean) => void = () => {},
): () => void {
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout>;
  const look = async () => {
    let now = job;
    let answered = true;
    try {
      now = await api.job(job.id, AbortSignal.any([controller.signal, AbortSignal.timeout(ANSWER_MS)]));
    } catch (error) {
      answered = error instanceof ApiError;
      // The server remembers its last jobs, so it is not the server that started this one.
      if (error instanceof ApiError && error.status === 404) {
        now = { ...job, status: "failed", message: "the server was restarted, and that ended the job" };
      }
    }
    if (controller.signal.aborted) return;
    onAnswered(answered);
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
  /** The server did not answer the last time: nobody knows whether the job still runs. */
  silent: boolean;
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
  const [silent, setSilent] = useState(false);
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
    setSilent(false);
    if (running) return followJob(running, update, (answered) => setSilent(!answered));
    // One follower for each job: it reports every change of it.
  }, [running?.id, update]);

  return {
    job,
    busy: running !== null,
    stopping,
    silent,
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
  const [starting, setStarting] = useState(false);
  const start = () => {
    setStarting(true);
    jobs
      .start(body())
      .then(
        (job) => {
          setError(undefined);
          onStart?.(job);
        },
        (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)),
      )
      .finally(() => setStarting(false));
  };
  return (
    <div className="start-job">
      <button type="button" className="button" disabled={disabled || starting || jobs.busy} onClick={start}>
        {children}
      </button>
      {starting && !jobs.busy && (
        <span className="note">
          <Waiting>Starting…</Waiting>
        </span>
      )}
      {jobs.busy && jobs.job && !jobs.silent && (
        <>
          <span className="note">
            <Waiting since={Date.parse(jobs.job.started_at)}>
              A job is running. Wait for its end, or stop it above.
            </Waiting>
          </span>
          <JobProgress job={jobs.job} />
        </>
      )}
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
