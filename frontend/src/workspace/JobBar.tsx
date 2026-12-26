import { hashOf } from "../route";
import { Waiting } from "../waiting";
import { JobProgress, jobText } from "./JobProgress";
import type { Jobs } from "./jobs";

/** The job that runs or has just ended, on every page: it goes on while the user looks elsewhere. */
export function JobBar({
  jobs,
  shown,
}: {
  jobs: Jobs;
  /** The dataset whose page is open: there is no need to open it. */
  shown: string | null;
}) {
  const { job } = jobs;
  if (!job) return null;
  const { title, detail } = jobText(job);
  const running = job.status === "running";
  // Nothing may turn when nobody knows whether the job still runs.
  const alive = running && !jobs.silent;
  return (
    <section className="job" data-status={job.status} aria-label="Work in progress">
      <div className="job-text">
        <p role="status">{alive ? <Waiting since={Date.parse(job.started_at)}>{title}</Waiting> : title}</p>
        {alive && <JobProgress job={job} />}
        {!running && detail && <p className="note">{detail}</p>}
        {running && jobs.silent && (
          <p className="problem">The server does not answer. Look at the terminal where it runs.</p>
        )}
      </div>
      <div className="job-actions">
        {running ? (
          <button type="button" className="button" disabled={jobs.stopping} onClick={jobs.stop}>
            {jobs.stopping ? "Stopping…" : "Stop"}
          </button>
        ) : (
          <>
            {job.status === "succeeded" && job.dataset !== shown && (
              <a className="button" href={hashOf({ page: "data", dataset: job.dataset })}>
                Open
              </a>
            )}
            <button type="button" className="button" onClick={jobs.dismiss}>
              Close
            </button>
          </>
        )}
      </div>
    </section>
  );
}
