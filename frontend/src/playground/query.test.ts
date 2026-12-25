import { describe, expect, it } from "vitest";
import type { Params } from "./params";
import {
  approxLabel,
  approxRequest,
  loadingMessage,
  mapQuery,
  method,
  queryPoint,
  searchFrom,
  searchingMessage,
} from "./query";

const PARAMS: Params = {
  approx: "hnsw",
  dim: 2,
  seed: 7,
  n_points: 3_000,
  n_clusters: 12,
  spread: 0.15,
  k: 10,
  m: 3,
  ef_construction: 8,
  ef_search: 10,
  nlist: 32,
  nprobe: 1,
};

describe("playground request", () => {
  it("asks for exactly one approximate index", () => {
    expect(approxRequest(PARAMS)).toEqual({ hnsw: { m: 3, ef_construction: 8, ef_search: 10 } });
    expect(approxRequest({ ...PARAMS, approx: "ivf" })).toEqual({ ivf: { nlist: 32, nprobe: 1 } });
  });

  it("names the FAISS index and its parameters", () => {
    expect(approxLabel(PARAMS)).toEqual({
      index: "IndexHNSWFlat",
      detail: "M 3 · efConstruction 8 · efSearch 10",
    });
    expect(approxLabel({ ...PARAMS, approx: "ivf", nprobe: 4 })).toEqual({
      index: "IndexIVFFlat",
      detail: "nlist 32 · nprobe 4",
    });
  });

  it("says how many IVF cells the search scans", () => {
    expect(method({ ...PARAMS, approx: "ivf", nprobe: 1 })).toContain("the cell whose center is nearest");
    expect(method({ ...PARAMS, approx: "ivf", nprobe: 4 })).toContain("the 4 cells whose centers are nearest");
    expect(method(PARAMS)).toContain("proximity graph");
  });
});

describe("stored-dataset query", () => {
  const dots = [
    [4, 5],
    [1, 0],
  ];

  it("is the spot clicked on this map, wherever it is", () => {
    expect(mapQuery({ map: "glove:2", spot: [0.3, -7] }, "glove:2", dots)).toEqual([0.3, -7]);
  });

  it("starts on the first dot of a map not clicked yet", () => {
    expect(mapQuery(null, "glove:2", dots)).toEqual([4, 5]);
    // A spot clicked on another map (other sample, seed or dimension) means nothing here.
    expect(mapQuery({ map: "glove:3", spot: [0.3, -7, 1] }, "glove:2", dots)).toEqual([4, 5]);
  });

  it("is empty while the map has no dots", () => {
    expect(mapQuery(null, "glove:2", [])).toEqual([]);
  });
});

describe("typed question", () => {
  const dots = [
    [4, 5],
    [1, 0],
  ];

  it("replaces the spot in the request, never both", () => {
    expect(searchFrom({ question: "Who?" }, "glove:2", dots)).toEqual({ question: "Who?" });
    expect(searchFrom({ map: "glove:2", spot: [0.3, -7] }, "glove:2", dots)).toEqual({ query: [0.3, -7] });
    expect(searchFrom(null, "glove:2", dots)).toEqual({ query: [4, 5] });
  });

  it("stays the same on every map, unlike a spot", () => {
    expect(searchFrom({ question: "Who?" }, "glove:3", [[1, 2, 3]])).toEqual({ question: "Who?" });
  });

  it("is drawn where the server's answer puts it", () => {
    expect(queryPoint({ question: "Who?" }, [2, 2], dots)).toEqual([2, 2]);
    // No answer on this map yet: the first dot, dimmed as a result that is still loading.
    expect(queryPoint({ question: "Who?" }, undefined, dots)).toEqual([4, 5]);
  });

  it("leaves a picked spot where the user put it, whatever was answered before", () => {
    expect(queryPoint({ query: [0.3, -7] }, [2, 2], dots)).toEqual([0.3, -7]);
  });
});

describe("loading message", () => {
  it("names the stored dataset whose t-SNE map is being drawn, and how long it can take", () => {
    expect(loadingMessage("glove")).toContain("Drawing the t-SNE map of glove");
    expect(loadingMessage("glove")).toContain("up to about 2 minutes for 10,000 vectors in 3-D");
  });

  it("says points for synthetic data", () => {
    expect(loadingMessage(undefined)).toBe("Loading the points…");
  });

  it("says why a search takes long, and names the model only for a question", () => {
    const wiki = { name: "wiki", dim: 8, n_base: 990, n_queries: 10, n_vectors: 1_000, n_searched: 1_000, public: false, source_hnsw: null, has_text: true, question_model: { name: "bge-m3-int8", host: null }, live: null };
    expect(searchingMessage(wiki, false)).toBe(
      "Searching all 1,000 vectors. A new index over many vectors can take minutes.",
    );
    expect(searchingMessage(wiki, true)).toContain("The first question loads the model");
    const own = { ...wiki, question_model: { name: "mine", host: "localhost:11434" } };
    expect(searchingMessage(own, true)).not.toContain("loads the model");
  });
});
