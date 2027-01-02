import { describe, expect, it } from "vitest";
import type { SearchResponse } from "../api";
import type { RequestState } from "../useRequest";
import { type Answered, ratingsOnScreen, relevanceOnMap, wantedChunks } from "./useRelevance";

const timing = { median: 1, min: 1, max: 1 };
const RESULT: SearchResponse = {
  metric: "cosine",
  k: 2,
  query: [0, 1],
  approx_index: "hnsw",
  exact: { ids: [9, 4], scores: [0.9, 0.8] },
  approx: { ids: [9, 6], scores: [0.9, 0.7] },
  matched_ids: [9],
  missed_ids: [4],
  incorrect_ids: [6],
  recall: 0.5,
  map_recall: 0,
  n_searched: 10,
  positions: null,
  empty_slots: 0,
  ivf: null,
  embed_ms: 40,
  passages: [],
  timing_us: { exact: timing, approx: timing, repeats: 1 },
};

describe("wantedChunks", () => {
  it("takes the chunks of both lists for a typed question", () => {
    expect(wantedChunks(true, "where?", RESULT)).toEqual({ question: "where?", rows: [4, 6, 9] });
  });

  it("wants nothing while relevance is off, so nothing leaves the computer", () => {
    expect(wantedChunks(false, "where?", RESULT)).toBeNull();
  });

  it("wants nothing for a spot on the map, before an answer, and for data without text", () => {
    expect(wantedChunks(true, null, RESULT)).toBeNull();
    expect(wantedChunks(true, "where?", undefined)).toBeNull();
    expect(wantedChunks(true, "where?", { ...RESULT, passages: null })).toBeNull();
  });
});

describe("ratingsOnScreen", () => {
  const WANTED = { question: "where?", rows: [4, 6, 9] };
  const answered = (question: string, chunks: [number, number | null][]): Answered => ({
    question,
    relevance: new Map(chunks),
    nSent: chunks.length,
  });
  const request = (more: Partial<RequestState<Answered>> = {}): RequestState<Answered> => ({
    data: undefined,
    dataKey: undefined,
    error: undefined,
    loading: false,
    ...more,
  });
  const shown = (more: Partial<RequestState<Answered>>) => ratingsOnScreen(WANTED, "now", request(more));
  const ALL = answered("where?", [[4, 0.9], [6, null], [9, 0.1]]);

  it("is nothing when no chunk is wanted, also with an old answer", () => {
    expect(ratingsOnScreen(null, null, request({ data: ALL }))).toBeUndefined();
  });

  it("is complete when every chunk has its answer, also one without text", () => {
    const ratings = shown({ data: ALL });
    expect(ratings?.complete).toBe(true);
    expect([...(ratings?.relevance ?? [])]).toEqual([[4, 0.9], [6, null], [9, 0.1]]);
  });

  it("keeps the known numbers while the model rates new chunks for the same question", () => {
    const ratings = shown({ data: answered("where?", [[4, 0.9], [7, 0.2]]), loading: true });
    expect(ratings?.relevance.get(4)).toBe(0.9);
    expect(ratings?.relevance.has(6)).toBe(false);
    expect(ratings?.complete).toBe(false);
    expect(ratings?.error).toBeUndefined();
  });

  it("never shows the numbers of another question", () => {
    const ratings = shown({ data: answered("who?", [[4, 0.9], [6, 0.8], [9, 0.7]]) });
    expect(ratings?.relevance.size).toBe(0);
    expect(ratings?.complete).toBe(false);
  });

  it("says why a chunk has no number, but never with the error of another request", () => {
    expect(shown({ error: "no capacity", errorKey: "now" })?.error).toBe("no capacity");
    expect(shown({ error: "no capacity", errorKey: "before" })?.error).toBeUndefined();
  });

  it("needs no error when every chunk on screen has its answer", () => {
    expect(shown({ data: ALL, error: "no capacity", errorKey: "now" })?.error).toBeUndefined();
  });

  it("stays the same object between two answers, so the map is not drawn again for nothing", () => {
    expect(shown({ data: ALL })?.relevance).toBe(shown({ data: ALL, loading: true })?.relevance);
    expect(shown({})?.relevance).toBe(shown({ loading: true })?.relevance);
  });
});

describe("relevanceOnMap", () => {
  const RATINGS = { relevance: new Map([[4, 0.9]]), complete: true };
  const SHOWN = { on: true, colored: true, unasked: false, ratings: RATINGS };

  it("colors the map only while the user wants it, for a typed question", () => {
    expect(relevanceOnMap(SHOWN)).toBe(RATINGS.relevance);
    expect(relevanceOnMap({ ...SHOWN, colored: false })).toBeUndefined();
    expect(relevanceOnMap({ ...SHOWN, on: false })).toBeUndefined();
    expect(relevanceOnMap({ ...SHOWN, unasked: true })).toBeUndefined();
  });

  it("keeps the map in this mode while the next question is searched, without numbers", () => {
    const waiting = { ...SHOWN, ratings: undefined };
    expect(relevanceOnMap(waiting)?.size).toBe(0);
    expect(relevanceOnMap(waiting)).toBe(relevanceOnMap(waiting));
  });
});
