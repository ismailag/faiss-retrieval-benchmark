import { describe, expect, it } from "vitest";
import type { ConfigResponse } from "../api";
import { paramsFrom } from "./Controls";

const DEFAULTS: ConfigResponse["defaults"] = {
  dim: 3,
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

describe("paramsFrom", () => {
  it("starts on HNSW with the API's defaults", () => {
    expect(paramsFrom(DEFAULTS)).toEqual({ approx: "hnsw", ...DEFAULTS });
  });

  it("accepts only 2 or 3 dimensions", () => {
    expect(paramsFrom({ ...DEFAULTS, dim: 2 }).dim).toBe(2);
    expect(paramsFrom({ ...DEFAULTS, dim: 5 }).dim).toBe(2);
  });
});
