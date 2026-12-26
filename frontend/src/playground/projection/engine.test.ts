import { describe, expect, it } from "vitest";
import type { SearchResponse } from "../../api";
import { type DrawnSearch, searchStrength } from "./engine";

const timing = { median: 1, min: 1, max: 1 };
const RESULT: SearchResponse = {
  metric: "cosine",
  k: 1,
  query: [0.5, 0.5],
  approx_index: "hnsw",
  exact: { ids: [1], scores: [0.9] },
  approx: { ids: [1], scores: [0.9] },
  matched_ids: [1],
  missed_ids: [],
  incorrect_ids: [],
  recall: 1,
  map_recall: 1,
  n_searched: 5,
  positions: null,
  empty_slots: 0,
  ivf: null,
  embed_ms: null,
  passages: null,
  timing_us: { exact: timing, approx: timing, repeats: 1 },
};
const SEARCH: DrawnSearch = { result: RESULT, pending: false, query: [0.5, 0.5], hidden: new Set() };

describe("the search on the projection", () => {
  it("is drawn in full when it answers what the page shows", () => {
    expect(searchStrength(SEARCH, false)).toBe(1);
  });

  it("dims while a newer search runs, and for another query", () => {
    const dimmed = searchStrength({ ...SEARCH, pending: true }, false);
    expect(dimmed).toBeLessThan(1);
    expect(searchStrength({ ...SEARCH, query: [0.1, 0.5] }, false)).toBe(dimmed);
    expect(searchStrength({ ...SEARCH, result: undefined }, false)).toBe(dimmed);
  });

  it("goes behind an inspected dot, whose neighbors have rings and lines too", () => {
    expect(searchStrength(SEARCH, true)).toBeLessThan(searchStrength({ ...SEARCH, pending: true }, false));
  });
});
