import type { Job } from "../api";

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
  if (kind === "import" || kind === "embedding") {
    const texts = message.split("\n").slice(1).join(" ");
    return { title, detail: texts.replace(" (0 vectors have none)", "") };
  }
  return { title, detail: kind === "model_check" ? message : "" };
}

/** How far a job is, when its progress names a part of a whole: "embedded 640 of 3,193 texts". */
export function jobShare(message: string): { done: number; total: number } | null {
  const found = /([\d,]+) of ([\d,]+)/.exec(message);
  const [done, total] = [found?.[1], found?.[2]].map((n) => Number(n?.replaceAll(",", "")));
  return done === undefined || !total ? null : { done, total };
}

/** The last progress of a running job, with a bar when the job says how far it is. */
export function JobProgress({ job }: { job: Job }) {
  const share = jobShare(job.message);
  return (
    <div className="job-progress">
      <p className="note">{job.message}</p>
      {share && <progress value={share.done} max={share.total} aria-label="Progress of the job" />}
    </div>
  );
}
