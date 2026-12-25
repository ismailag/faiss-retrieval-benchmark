import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { LiveSearchResponse, StoredDataset } from "../api";
import { DOCS, textOf } from "../playground/fixtures";
import { LiveAnswer, LiveTest, appEf, liveSentence, onScreen } from "./LiveTest";

const COPY: StoredDataset = { ...DOCS, live: { host: "db.example:6333", problem: null } };
const SEARCH = { dataset: { dim: 2 as const, seed: 7, n_points: 100 }, question: "where?", k: 3 };

/** The exact search finds rivers, lakes and seas; the normal search lost the lakes. */
const LOST: LiveSearchResponse = {
  k: 3,
  exact: [
    { rank: 1, score: 0.91, text: "rivers", lost: false },
    { rank: 2, score: 0.82, text: "<b>lakes</b>", lost: true },
    { rank: 3, score: 0.73, text: null, lost: false },
  ],
  instead: [{ rank: 3, score: 0.64, text: "trees", lost: false }],
  n_points: 4_800,
  n_indexed: 4_700,
};
const FOUND: LiveSearchResponse = { ...LOST, exact: LOST.exact.map((t) => ({ ...t, lost: false })), instead: [] };

const card = (dataset: StoredDataset, search: typeof SEARCH | null = SEARCH, ef = "") =>
  renderToStaticMarkup(<LiveTest dataset={dataset} search={search} ef={ef} onEf={() => {}} />);
const answer = (result: LiveSearchResponse) => textOf(renderToStaticMarkup(<LiveAnswer dataset={COPY} answer={result} />));

describe("liveSentence", () => {
  it("counts what the real database lost, and names the best of it", () => {
    expect(liveSentence(LOST)).toBe("Your Qdrant lost 1 of 3 texts. The best lost text was rank 2.");
    expect(liveSentence(FOUND)).toBe("Your Qdrant found all 3 texts that its exact search found.");
  });

  it("counts the texts that there are, not the ones that were asked for", () => {
    expect(liveSentence({ ...FOUND, k: 10 })).toContain("all 3 texts");
    expect(liveSentence({ ...FOUND, exact: [] })).toBe("Your Qdrant holds no texts now.");
  });
});

describe("the answer of the real database", () => {
  it("marks the lost texts and lists what came instead, as text and never as markup", () => {
    expect(answer(LOST)).toMatch(/1 found 0\.91 rivers.*2 lost 0\.82.*3 found 0\.73 no text.*instead.*3 approx-only 0\.64 trees/);
    expect(renderToStaticMarkup(<LiveAnswer dataset={COPY} answer={LOST} />)).toContain("&lt;b&gt;lakes&lt;/b&gt;");
    expect(answer(FOUND)).not.toContain("instead");
  });

  it("names how much of the data is in the index", () => {
    expect(answer(LOST)).toContain("4,800 vectors, 4,700 of them in its HNSW index");
  });

  it("does not praise an index that is not there", () => {
    const none = answer({ ...FOUND, n_indexed: 0 });
    expect(none).toContain("no HNSW index for this data yet");
    expect(none).toContain("compares every vector, so it loses nothing");
    expect(answer(FOUND)).not.toContain("compares every vector");
  });

  it("does not explain a loss with a missing index", () => {
    expect(answer({ ...LOST, n_indexed: 0 })).not.toContain("loses nothing");
  });

  it("says when the database changed after the copy", () => {
    expect(answer({ ...LOST, n_points: 5_000 })).toContain("The copy holds 4,800 vectors");
    expect(answer(LOST)).not.toContain("The copy holds");
  });

  it("says what one search covers", () => {
    expect(answer(FOUND)).toContain("one search");
    expect(answer(FOUND)).toContain("filters, hybrid search or a reranker");
  });
});

describe("LiveTest", () => {
  it("says what it sends, and where, before anything is sent", () => {
    const shown = textOf(card(COPY));
    expect(shown).toContain("Your real database");
    expect(shown).toContain("The button sends 2 searches to db.example:6333");
    expect(shown).toContain("only reads");
    expect(card(COPY)).toMatch(/<button[^>]*class="button">Test this search on my Qdrant</);
  });

  it("says that a question goes to the user's own model once more", () => {
    const own = { ...COPY, question_model: { name: "mine", host: "llm.example" } };
    expect(textOf(card(own))).toContain("Your question goes to llm.example once more");
    expect(textOf(card(COPY))).not.toContain("once more");
    const spot = { dataset: SEARCH.dataset, query: [0, 1], k: 3 };
    const html = renderToStaticMarkup(<LiveTest dataset={own} search={spot} ef="" onEf={() => {}} />);
    expect(textOf(html)).not.toContain("once more");
  });

  it("waits for a search to test", () => {
    const html = card(COPY, null);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Test this search/);
    expect(textOf(html)).toContain("First ask a question or click the map");
  });

  it("refuses a value that is no whole number", () => {
    expect(card(COPY, SEARCH, "12.5")).toMatch(/<button[^>]*disabled=""[^>]*>Test this search/);
    expect(textOf(card(COPY, SEARCH, "12.5"))).toContain("a whole number from 1 to 10,000");
  });

  it("gives the reason when a copy has no live test, and no button", () => {
    const html = card({ ...COPY, live: { host: "db.example", problem: "the vectors were made on this computer" } });
    expect(textOf(html)).toContain("the vectors were made on this computer");
    expect(html).not.toContain("<button");
  });

  it("is not there for data that is no copy of a database", () => {
    expect(card({ ...DOCS, live: null })).toBe("");
  });
});

describe("appEf", () => {
  it("reads a whole number, and nothing as the default of the database", () => {
    expect([appEf(""), appEf(" "), appEf("64"), appEf(" 10000 ")]).toEqual([null, null, 64, 10_000]);
  });

  it("knows what is no value", () => {
    expect(["0", "-1", "1.5", "1e3", "abc", "10001"].map(appEf)).toEqual(Array(6).fill(undefined));
  });
});

describe("what is on screen", () => {
  const done = { data: LOST, dataKey: "a|1", error: undefined, loading: false };

  it("is the answer to this search only: another question takes it away", () => {
    expect(onScreen("a", { search: "a", times: 1 }, done)).toEqual({ answer: LOST });
    expect(onScreen("b", { search: "a", times: 1 }, done)).toEqual({});
    expect(onScreen(null, { search: "a", times: 1 }, done)).toEqual({});
  });

  it("is nothing before the click", () => {
    expect(onScreen("a", null, { data: undefined, dataKey: undefined, error: undefined, loading: true })).toEqual({});
  });

  it("is the waiting sign from the click to the answer, also the second time", () => {
    expect(onScreen("a", { search: "a", times: 1 }, { ...done, data: undefined, dataKey: undefined, loading: true })).toEqual({ waiting: true });
    expect(onScreen("a", { search: "a", times: 2 }, { ...done, loading: true })).toEqual({ waiting: true });
    expect(onScreen("a", { search: "a", times: 2 }, done)).toEqual({ waiting: true });
  });

  it("is the error of this search, not an old answer", () => {
    const failed = { ...done, dataKey: "a|1", error: "refused" };
    expect(onScreen("a", { search: "a", times: 2 }, failed)).toEqual({ error: "refused" });
  });
});
