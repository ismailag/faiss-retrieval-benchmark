import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job } from "../api";
import { JOB, NO_JOBS, textOf } from "../playground/fixtures";
import { JobBar } from "./JobBar";
import { jobShare, jobText } from "./JobProgress";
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

  it("says when the server does not answer, and when it answers again", async () => {
    serve("offline", 500, JOB, { ...JOB, status: "succeeded" });
    const answered = vi.fn();

    followJob(JOB, vi.fn(), answered);
    await vi.advanceTimersByTimeAsync(10_000);

    // A 500 is an answer: the server is there.
    expect(answered.mock.calls).toEqual([[false], [true], [true], [true]]);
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
    const all = message.replace("(1 vector has none)", "(0 vectors have none)");
    expect(jobText({ ...JOB, status: "succeeded", message: all }).detail).toBe("text kept from the field 'body'");
  });
});

describe("jobShare", () => {
  it("reads how far a job is from its progress", () => {
    expect(jobShare("7 of 35 steps done. Now: HNSW M=16 efC=200 (round 2 of 5)")).toEqual({ done: 7, total: 35 });
    expect(jobShare("embedded 1,625 of 3,193 texts")).toEqual({ done: 1625, total: 3193 });
    expect(jobShare("downloaded 52 of 586 MB")).toEqual({ done: 52, total: 586 });
  });

  it("knows no share when the progress names none", () => {
    expect(jobShare("starting")).toBeNull();
    expect(jobShare("read 4,000 points from http://localhost:6333/collections/docs")).toBeNull();
    expect(jobShare("embedded 0 of 0 texts")).toBeNull();
  });
});

describe("JobBar", () => {
  const bar = (job: Job | null, stopping = false, silent = false, shown: string | null = null) =>
    renderToStaticMarkup(<JobBar jobs={{ ...NO_JOBS, job, stopping, silent }} shown={shown} />);

  it("shows that a job runs: a turning mark, the time and how far it is", () => {
    const html = bar({ ...JOB, message: "embedded 640 of 3,193 texts" });
    expect(html).toContain('class="spinner"');
    expect(html).toContain('class="elapsed"');
    expect(html).toMatch(/<progress[^>]*max="3193"[^>]*value="640"|<progress[^>]*value="640"[^>]*max="3193"/);
    expect(bar(JOB)).not.toContain("<progress");
    expect(bar({ ...JOB, status: "succeeded" })).not.toMatch(/spinner|elapsed|<progress/);
  });

  it("does not look alive when the server does not answer", () => {
    const html = bar(JOB, false, true);
    expect(html).not.toContain("spinner");
    expect(textOf(html)).toContain("The server does not answer");
  });

  it("is not there without a job", () => {
    expect(bar(null)).toBe("");
  });

  it("stops a running job, and opens the data of one that worked", () => {
    expect(textOf(bar(JOB))).toMatch(/Stop $/);
    expect(bar(JOB, true)).toMatch(/<button[^>]*disabled[^>]*>Stopping…/);
    expect(bar({ ...JOB, status: "succeeded" })).toContain('href="#/data/docs"');
    expect(bar({ ...JOB, status: "failed" })).not.toContain("href");
  });

  it("does not offer to open the page that is open", () => {
    expect(bar({ ...JOB, status: "succeeded" }, false, false, "docs")).not.toContain("href");
    expect(bar({ ...JOB, status: "succeeded" }, false, false, "other")).toContain('href="#/data/docs"');
  });
});

describe("StartJob", () => {
  it("waits while a job runs", () => {
    const button = (busy: boolean) =>
      renderToStaticMarkup(
        <StartJob jobs={{ ...NO_JOBS, busy, job: busy ? { ...JOB, message: "2 of 8 steps done" } : null }} body={() => ({ kind: "advise", dataset: "docs" })}>
          Go
        </StartJob>,
      );
    expect(button(false)).not.toContain("disabled");
    expect(button(true)).toContain("disabled");
    expect(textOf(button(true))).toContain("A job is running");
    // The button can be far below the bar, so the progress is here too.
    expect(button(true)).toContain("<progress");
    expect(textOf(button(true))).toContain("2 of 8 steps done");
  });
});
