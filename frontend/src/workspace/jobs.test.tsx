import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job } from "../api";
import { JOB, NO_JOBS, textOf } from "../playground/fixtures";
import { JobBar, jobText } from "./JobBar";
import { StartJob, followJob } from "./jobs";

describe("followJob", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  /** A server that gives these answers in turn. */
  function serve(...answers: (Job | number | "offline")[]) {
    const fetched = vi.fn(async (_url: string) => {
      const next = answers.shift();
      if (next === undefined || next === "offline") throw new TypeError("Failed to fetch");
      return typeof next === "number"
        ? new Response(JSON.stringify({ detail: "no job has this id" }), { status: next })
        : new Response(JSON.stringify(next));
    });
    vi.stubGlobal("fetch", fetched);
    return fetched;
  }
  const seen = (onChange: ReturnType<typeof vi.fn>) => onChange.mock.calls.map(([job]) => [job.status, job.message]);

  it("reports the progress, then the end, and asks no more", async () => {
    const done: Job = { ...JOB, status: "succeeded", message: "imported" };
    const fetched = serve({ ...JOB, message: "read 4,000 points" }, done);
    const onChange = vi.fn();

    followJob(JOB, onChange);
    await vi.advanceTimersByTimeAsync(10_000);

    expect(seen(onChange)).toEqual([
      ["running", "read 4,000 points"],
      ["succeeded", "imported"],
    ]);
    expect(fetched).toHaveBeenCalledTimes(2);
  });

  it("goes on after an answer that did not come", async () => {
    serve("offline", { ...JOB, status: "succeeded", message: "imported" });
    const onChange = vi.fn();

    followJob(JOB, onChange);
    await vi.advanceTimersByTimeAsync(10_000);

    expect(seen(onChange)).toEqual([["succeeded", "imported"]]);
  });

  it("ends a job that the server does not know any more", async () => {
    serve(404);
    const onChange = vi.fn();

    followJob(JOB, onChange);
    await vi.advanceTimersByTimeAsync(10_000);

    expect(seen(onChange)).toEqual([["failed", "the server was restarted, and that ended the job"]]);
  });

  it("asks nothing after it was stopped", async () => {
    const fetched = serve(JOB);
    followJob(JOB, vi.fn())();
    await vi.advanceTimersByTimeAsync(10_000);

    expect(fetched).not.toHaveBeenCalled();
  });
});

describe("jobText", () => {
  it("shows the server's progress and its reason for a failure", () => {
    expect(jobText(JOB)).toEqual({ title: "Copying your data to docs", detail: "read 2,000 points" });
    const failed: Job = { ...JOB, status: "failed", message: "cannot read Qdrant" };
    expect(jobText(failed)).toEqual({ title: "The copy failed: docs", detail: "cannot read Qdrant" });
  });

  it("leaves out the checksums of a finished copy and keeps what it says about the texts", () => {
    const message = "imported docs: 90 base vectors; SHA-256 abc\ntext kept from the field 'body' (1 vector has none)";
    expect(jobText({ ...JOB, status: "succeeded", message }).detail).toBe(
      "text kept from the field 'body' (1 vector has none)",
    );
    expect(jobText({ ...JOB, status: "succeeded", message: "imported docs; SHA-256 abc" }).detail).toBe("");
  });
});

describe("JobBar", () => {
  const bar = (job: Job | null, stopping = false) =>
    renderToStaticMarkup(<JobBar jobs={{ ...NO_JOBS, job, stopping }} />);

  it("is not there without a job", () => {
    expect(bar(null)).toBe("");
  });

  it("stops a running job, and opens the data of one that worked", () => {
    expect(textOf(bar(JOB))).toMatch(/Stop $/);
    expect(bar(JOB, true)).toMatch(/<button[^>]*disabled[^>]*>Stopping…/);
    expect(bar({ ...JOB, status: "succeeded" })).toContain('href="#/data/docs"');
    expect(bar({ ...JOB, status: "failed" })).not.toContain("href");
  });
});

describe("StartJob", () => {
  it("waits while a job runs", () => {
    const button = (busy: boolean) =>
      renderToStaticMarkup(
        <StartJob jobs={{ ...NO_JOBS, busy }} body={() => ({ kind: "advise", dataset: "docs" })}>
          Go
        </StartJob>,
      );
    expect(button(false)).not.toContain("disabled");
    expect(button(true)).toContain("disabled");
    expect(textOf(button(true))).toContain("A job is running");
  });
});
