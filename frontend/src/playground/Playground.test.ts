import { describe, expect, it } from "vitest";
import type { Params } from "./Controls";
import { approxLabel, approxRequest, method } from "./Playground";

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
