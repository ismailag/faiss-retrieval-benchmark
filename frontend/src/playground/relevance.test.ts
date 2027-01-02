import { describe, expect, it } from "vitest";
import type { SearchResponse } from "../api";
import { type Relevance, byRelevance, insights, isRelevant, rowsToRate } from "./relevance";

const timing = { median: 1, min: 1, max: 1 };

/** Exact search finds 7, 5 and 9; HNSW finds 5, 9 and 11: it lost 7, the nearest. */
const RESULT: SearchResponse = {
  metric: "cosine",
  k: 3,
  query: [0.1, 0.2],
  approx_index: "hnsw",
  exact: { ids: [7, 5, 9], scores: [0.91, 0.82, 0.73] },
  approx: { ids: [5, 9, 11], scores: [0.82, 0.73, 0.64] },
  matched_ids: [5, 9],
  missed_ids: [7],
  incorrect_ids: [11],
  recall: 2 / 3,
  map_recall: 0,
  n_searched: 5,
  positions: null,
  empty_slots: 0,
  ivf: null,
  embed_ms: 40,
  passages: [],
  timing_us: { exact: timing, approx: timing, repeats: 1 },
};
const PERFECT: SearchResponse = {
  ...RESULT,
  approx: RESULT.exact,
  matched_ids: [7, 5, 9],
  missed_ids: [],
  incorrect_ids: [],
  recall: 1,
};

const rated = (values: Record<number, number | null>): Relevance =>
  new Map(Object.entries(values).map(([row, value]) => [Number(row), value]));
const says = (values: Record<number, number | null>, result = RESULT) => insights(result, rated(values));

describe("rowsToRate", () => {
  it("takes every chunk of both lists once", () => {
    expect(rowsToRate(RESULT)).toEqual([5, 7, 9, 11]);
  });

  it("does not change when only the ranks do, so nothing is asked again", () => {
    const other = { ...RESULT, approx: { ids: [11, 9, 5], scores: [0.9, 0.8, 0.7] } };
    expect(rowsToRate(other)).toEqual(rowsToRate(RESULT));
  });
});

describe("isRelevant", () => {
  it("starts at 0.50, as the page shows it", () => {
    expect([0.5, 0.496, 1].map(isRelevant)).toEqual([true, true, true]);
    expect([0.494, 0, null, undefined].map(isRelevant)).toEqual([false, false, false, false]);
  });
});

describe("byRelevance", () => {
  const chunks = [5, 7, 9, 11, 13].map((id) => ({ id }));

  it("puts the most relevant chunk first, and those without a number last", () => {
    const order = byRelevance(chunks, rated({ 5: 0.1, 7: null, 9: 0.9, 11: 0.4 }));
    expect(order.map((chunk) => chunk.id)).toEqual([9, 11, 5, 7, 13]);
  });

  it("keeps the order by cosine between equal ones", () => {
    const order = byRelevance(chunks, rated({ 5: 0.2, 7: 0.2, 9: 0.8, 11: 0.8, 13: 0.2 }));
    expect(order.map((chunk) => chunk.id)).toEqual([9, 11, 5, 7, 13]);
  });

  it("orders by the whole number, also where the page shows the same two digits", () => {
    const order = byRelevance(chunks.slice(0, 2), rated({ 5: 0.9951, 7: 0.9983 }));
    expect(order.map((chunk) => chunk.id)).toEqual([7, 5]);
  });
});

describe("insights", () => {
  it("names the loss of the most relevant chunk, and the best one that came back", () => {
    expect(says({ 7: 0.97, 5: 0.41, 9: 0.1, 11: 0.2 })).toEqual([
      { text: "HNSW missed the most relevant chunk (0.97). The best one that it returned has 0.41.", mark: "lost" },
    ]);
    const ivf = says({ 7: 0.97, 5: 0.41, 9: 0.1, 11: 0.2 }, { ...RESULT, approx_index: "ivf" });
    expect(ivf[0]?.text).toContain("IVF missed the most relevant chunk");
  });

  it("gives no alarm when a relevant chunk came back too", () => {
    expect(says({ 7: 0.99, 5: 0.98, 9: 0.97, 11: 0.1 })).toEqual([
      { text: "HNSW missed the most relevant chunk (0.99). The best one that it returned has 0.98." },
    ]);
    expect(says({ 7: 0.99, 5: 0.5, 9: 0.1, 11: 0.1 })[0]?.mark).toBeUndefined();
    expect(says({ 7: 0.99, 5: 0.49, 9: 0.1, 11: 0.1 })[0]?.mark).toBe("lost");
    expect(says({ 7: 0.99, 5: null, 9: null, 11: null })[0]?.mark).toBe("lost");
  });

  it("counts what came instead as returned", () => {
    expect(says({ 7: 0.8, 5: 0.1, 9: 0.1, 11: 0.9 })[0]?.text).toBe(
      "HNSW missed 1 relevant chunk (0.80), but it returned one that is rated at least as high (0.90).",
    );
  });

  it("counts the relevant chunks that are lost, when a better one came back", () => {
    const lost = { ...RESULT, missed_ids: [7, 9], approx: { ids: [5, 11], scores: [0.82, 0.64] } };
    expect(says({ 7: 0.91, 9: 0.6, 5: 0.97, 11: 0 }, lost)[0]).toEqual({
      text: "HNSW missed 2 relevant chunks (best 0.91), but it returned one that is rated at least as high (0.97).",
    });
  });

  it("does not call a chunk better when the page shows the same number", () => {
    expect(says({ 7: 0.9983, 5: 0.9951, 9: 0.1, 11: 0.1 })[0]?.text).toBe(
      "HNSW missed 1 relevant chunk (1.00), but it returned one that is rated at least as high (1.00).",
    );
  });

  it("says when only chunks without relevance are lost", () => {
    expect(says({ 7: 0.12, 5: 0.9, 9: 0.1, 11: 0.1 })[0]).toEqual({
      text: "No missed chunk is rated as relevant (best 0.12), so the loss likely costs little.",
    });
  });

  it("says when no chunk answers the question, and nothing else", () => {
    expect(says({ 7: 0.08, 5: 0.02, 9: 0.01, 11: 0.01 })).toEqual([
      {
        text:
          "No chunk is rated as relevant (best 0.08). The texts may hold no answer, and then a missed chunk costs " +
          "little. The model was made for English and Chinese, and reads only the start of a long chunk.",
        mark: "no-answer",
      },
    ]);
  });

  it("counts a chunk of exactly 0.50 as relevant", () => {
    expect(says({ 7: 0.5, 5: 0.2, 9: 0.1, 11: 0.1 })[0]?.text).toContain("missed the most relevant chunk (0.50)");
    expect(says({ 7: 0.5, 5: 0.6, 9: 0.1, 11: 0.1 })[0]?.text).toContain("missed 1 relevant chunk (0.50)");
  });

  it("speaks of no loss when nothing was missed", () => {
    expect(says({ 7: 0.9, 5: 0.5, 9: 0.1 }, PERFECT)).toEqual([]);
    expect(says({ 7: 0.08, 5: 0.02, 9: 0.01 }, PERFECT)[0]?.text).toBe(
      "No chunk is rated as relevant (best 0.08). The texts may hold no answer. The model was made for English and " +
        "Chinese, and reads only the start of a long chunk.",
    );
  });

  it("adds where cosine puts the first relevant chunk", () => {
    expect(says({ 7: 0.2, 5: 0.3, 9: 0.9 }, PERFECT)).toEqual([
      { text: "Cosine puts the first relevant chunk only at number 3." },
    ]);
    const both = says({ 7: 0.2, 5: 0.9, 9: 0.95, 11: 0.1 });
    expect(both.map((insight) => insight.text)).toEqual([
      "No missed chunk is rated as relevant (best 0.20), so the loss likely costs little.",
      "Cosine puts the first relevant chunk only at number 2.",
    ]);
  });

  it("does not blame cosine when its first chunk is relevant too", () => {
    expect(says({ 7: 0.9951, 5: 0.9983, 9: 0.1 }, PERFECT)).toEqual([]);
    expect(says({ 7: 0.97, 5: 0.98, 9: 0.99 }, PERFECT)).toEqual([]);
    expect(says({ 7: 0.5, 5: 0.99, 9: 0.1 }, PERFECT)).toEqual([]);
  });

  it("says when exact search does not return a relevant chunk", () => {
    expect(says({ 7: 0.2, 5: 0.3, 9: 0.1, 11: 0.9 }).at(-1)?.text).toBe(
      "Exact search does not return a relevant chunk: others are nearer by cosine.",
    );
    expect(says({ 7: 0.92, 5: 0.3, 9: 0.1, 11: 0.93 }).map((insight) => insight.text)).toEqual([
      "HNSW missed 1 relevant chunk (0.92), but it returned one that is rated at least as high (0.93).",
    ]);
  });

  it("leaves out chunks without text", () => {
    expect(says({ 7: null, 5: 0.9, 9: null, 11: 0.1 })).toEqual([
      { text: "Cosine puts the first relevant chunk only at number 2." },
    ]);
    expect(says({ 7: 0.9, 5: null, 9: null, 11: null })[0]?.text).toBe("HNSW missed the most relevant chunk (0.90).");
    expect(says({ 7: null, 5: null, 9: null, 11: null })).toEqual([]);
  });
});
