import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { QdrantCollection } from "../api";
import { JOB, NO_JOBS, textOf } from "../playground/fixtures";
import { Connect, QdrantCopy, S3VectorsCopy } from "./Connect";
import { sendsKeyInTheOpen } from "./fields";

const COLLECTION: QdrantCollection = {
  name: "Docs",
  n_points: 10_000,
  vectors: [
    { name: "dense", dim: 1_024, distance: "Cosine", hnsw: null },
    { name: "small", dim: 384, distance: "Dot", hnsw: null },
  ],
  text_fields: ["body", "title"],
};
const copy = { jobs: NO_JOBS, taken: ["docs"], onCopy: () => {} };
const qdrant = (collection: QdrantCollection, more = copy) =>
  renderToStaticMarkup(<QdrantCopy server={{ url: "http://q" }} collection={collection} {...more} />);

describe("Connect", () => {
  it("starts with the address, and asks for a key without showing it", () => {
    const html = renderToStaticMarkup(<Connect jobs={NO_JOBS} taken={[]} />);
    expect(textOf(html)).toContain("Where is your data?");
    expect(html).toMatch(/type="password"/);
    expect(textOf(html)).toContain("The key is not saved");
    expect(textOf(html)).not.toContain("What do you want to copy?");
  });

  it("numbers only the steps on this page, and says that the question model comes after the copy", () => {
    const html = renderToStaticMarkup(<Connect jobs={NO_JOBS} taken={[]} />);
    const numbers = [...html.matchAll(/class="step-number">(\d+)</g)].map((match) => match[1]);
    expect(numbers).toEqual(["1"]);
    expect(textOf(html)).toContain("You choose the question model after the copy, on the page of your data.");
  });
});

describe("what to copy from Qdrant", () => {
  it("picks the first vector, the field with the longest texts and a free name", () => {
    const html = qdrant(COLLECTION);
    expect(html).toMatch(/<option value="dense" selected="">dense · 1,024 dimensions</);
    expect(html).toMatch(/<option value="body" selected="">/);
    expect(html).toContain('value="docs-2"');
    expect(textOf(html)).toContain("About 10,000 vectors, 41 MB on this computer.");
    expect(textOf(html)).toContain("Your database is only read.");
  });

  it("says what is missing without text", () => {
    expect(textOf(qdrant({ ...COLLECTION, text_fields: [] }))).toContain("but no questions");
    expect(textOf(qdrant(COLLECTION))).not.toContain("but no questions");
  });

  it("cannot start while another job runs, or without a vector", () => {
    expect(qdrant(COLLECTION)).not.toMatch(/<button[^>]*disabled/);
    expect(qdrant(COLLECTION, { ...copy, jobs: { ...NO_JOBS, job: JOB, busy: true } })).toMatch(/<button[^>]*disabled/);
    expect(textOf(qdrant({ ...COLLECTION, vectors: [] }))).toContain("no vectors that this tool can copy");
  });
});

describe("what to copy from S3 Vectors", () => {
  it("picks the text key and warns about another distance", () => {
    const index = { name: "notes", dim: 1_024, distance: "euclidean", text_keys: ["text"] };
    const html = renderToStaticMarkup(<S3VectorsCopy source={{ bucket: "b" }} index={index} {...copy} />);
    expect(html).toMatch(/<option value="text" selected="">/);
    expect(textOf(html)).toContain("compares these vectors with euclidean");
  });
});

describe("a key on its way", () => {
  it("is readable for others only over http to another computer", () => {
    expect(sendsKeyInTheOpen("http://qdrant.example:6333")).toBe(true);
    for (const url of ["https://qdrant.example", "http://localhost:6333", "http://127.0.0.1:1", "http://[::1]:1", "q"]) {
      expect(sendsKeyInTheOpen(url)).toBe(false);
    }
    // A name that only starts like this computer's.
    expect(sendsKeyInTheOpen("http://localhost.example")).toBe(true);
  });
});
