import type { Job } from "../api";
import { hashOf } from "../route";
import type { Jobs } from "./jobs";

const WORDS: Record<Job["kind"], { running: string; succeeded: string; failed: string; cancelled: string }> = {
  import: {
    running: "Copying your data to",
    succeeded: "Your data is ready:",
    failed: "The copy failed:",
    cancelled: "The copy was stopped, and nothing was kept:",
  },
  advice: {
    running: "Measuring the settings for",
    succeeded: "The best settings are measured:",
    failed: "The measurement failed:",
    cancelled: "The measurement was stopped:",
  },
  model_check: {
    running: "Checking the question model of",
    succeeded: "You can ask questions now:",
    failed: "This question model does not fit:",
    cancelled: "The check was stopped:",
  },
  embedding: {
    running: "Making new vectors:",
    succeeded: "The new vectors are ready:",
    failed: "The new vectors failed:",
    cancelled: "The work was stopped, and nothing was kept:",
  },
};

/** What a job is doing, or how it ended, in one line, with what the server says about it. */
export function jobText({ kind, dataset, status, message }: Job): { title: string; detail: string } {
  const title = `${WORDS[kind][status]} ${dataset}`;
  if (status === "cancelled") return { title, detail: "" };
  if (status !== "succeeded") return { title, detail: message };
  // The first line of an import names counts and checksums; what follows is about the texts.
  if (kind === "import" || kind === "embedding") return { title, detail: message.split("\n").slice(1).join(" ") };
  return { title, detail: kind === "model_check" ? message : "" };
}

/** The job that runs or has just ended, on every page: it goes on while the user looks elsewhere. */
export function JobBar({ jobs }: { jobs: Jobs }) {
  const { job } = jobs;
  if (!job) return null;
  const { title, detail } = jobText(job);
  return (
    <section className="job" data-status={job.status} aria-label="Work in progress">
      <div>
        <p role="status">{title}</p>
        {detail && <p className="note">{detail}</p>}
      </div>
      <div className="job-actions">
        {job.status === "running" ? (
          <button type="button" className="button" disabled={jobs.stopping} onClick={jobs.stop}>
            {jobs.stopping ? "Stopping…" : "Stop"}
          </button>
        ) : (
          <>
            {job.status === "succeeded" && (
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
