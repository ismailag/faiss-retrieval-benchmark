import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { SearchResponse } from "../api";
import { MissCost, missSentence, weakMatch } from "./MissCost";

const timing = { median: 1, min: 1, max: 1 };

/** Exact search finds 5, 7, 9; HNSW finds 5, 9 and 11: it lost 7, the second best. */
const RESULT: SearchResponse = {
  metric: "cosine",
  k: 3,
  query: [0.1, 0.2],
  approx_index: "hnsw",
  exact: { ids: [5, 7, 9], scores: [0.91, 0.82, 0.73] },
  approx: { ids: [5, 9, 11], scores: [0.91, 0.73, 0.64] },
  matched_ids: [5, 9],
  missed_ids: [7],
  incorrect_ids: [11],
  recall: 2 / 3,
  map_recall: 0,
  empty_slots: 0,
  ivf: null,
  embed_ms: null,
  passages: [
    { row: 5, id: "a", text: "about rivers" },
    { row: 7, id: "b", text: "about <b>lakes</b>" },
    { row: 9, id: "c", text: null },
    { row: 11, id: "d", text: "about trees" },
  ],
  timing_us: { exact: timing, approx: timing, repeats: 1 },
};
const PERFECT: SearchResponse = {
  ...RESULT,
  approx: RESULT.exact,
  matched_ids: [5, 7, 9],
  missed_ids: [],
  incorrect_ids: [],
  recall: 1,
};

const panel = (result: SearchResponse) => renderToStaticMarkup(<MissCost result={result} loading={false} />);
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("missSentence", () => {
  it("counts the lost texts and names the best of them", () => {
    expect(missSentence(RESULT)).toBe("HNSW lost 1 of 3 texts. The best lost text was rank 2.");
  });

  it("takes the best rank, not the first id in the list", () => {
    const lost = { ...RESULT, matched_ids: [9], missed_ids: [7, 5] };
    expect(missSentence(lost)).toBe("HNSW lost 2 of 3 texts. The best lost text was rank 1.");
  });

  it("says when nothing was lost", () => {
    expect(missSentence({ ...PERFECT, approx_index: "ivf" })).toBe("IVF found all 3 texts that exact search found.");
  });
});

describe("weakMatch", () => {
  const asked = (best: number): SearchResponse => ({
    ...RESULT,
    embed_ms: 45,
    exact: { ids: [5, 7, 9], scores: [best, 0.4, 0.3] },
  });

  it("warns when no text is close to the question", () => {
    expect(weakMatch(asked(0.49))).toContain("No text is close to this question (best similarity 0.49)");
    expect(weakMatch(asked(0.49))).toContain("may hold no answer");
  });

  it("says nothing when a text is close", () => {
    expect(weakMatch(asked(0.5))).toBeUndefined();
    expect(weakMatch(asked(0.75))).toBeUndefined();
  });

  it("judges only questions: a clicked spot has no answer to miss", () => {
    expect(weakMatch({ ...asked(0.2), embed_ms: null })).toBeUndefined();
  });
});

describe("MissCost", () => {
  it("lists the exact texts in order and marks the lost ones", () => {
    const shown = text(panel(RESULT));
    expect(shown).toMatch(/1 found 0\.91 about rivers .*2 lost 0\.82 .*3 found 0\.73 /);
  });

  it("lists what came in instead, with its rank in the approximate list", () => {
    const shown = text(panel(RESULT));
    expect(shown).toMatch(/instead.* 3 approx-only 0\.64 about trees/);
    expect(text(panel(PERFECT))).not.toContain("instead");
  });

  it("shows a stored text as text, never as markup", () => {
    expect(panel(RESULT)).toContain("about &lt;b&gt;lakes&lt;/b&gt;");
  });

  it("says when the source had no text for a vector", () => {
    expect(text(panel(RESULT))).toContain("3 found 0.73 no text in the source");
  });

  it("is hidden for a dataset without text", () => {
    expect(panel({ ...RESULT, passages: null })).toBe("");
  });

  it("gives the command that makes questions possible, only where they are not", () => {
    const html = renderToStaticMarkup(<MissCost result={RESULT} loading={false} embedFrom="docs" />);
    expect(text(html)).toContain("vecbench data embed --from docs --name docs-bge");
    expect(panel(RESULT)).not.toContain("data embed");
  });

  it("says that the empty slots of IVF brought no text", () => {
    const empty = { ...RESULT, approx_index: "ivf" as const, approx: { ids: [5], scores: [0.91] }, incorrect_ids: [], empty_slots: 2 };
    expect(text(panel(empty))).toContain("2 result slots stayed empty");
  });
});
