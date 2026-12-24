import { describe, expect, it } from "vitest";
import { CONFIG, DOCS } from "./fixtures";
import { consistent, paramsFrom, searchedVectors, storedParams } from "./params";

describe("paramsFrom", () => {
  it("starts on HNSW with the API's defaults", () => {
    expect(paramsFrom(CONFIG.defaults)).toEqual({ approx: "hnsw", ...CONFIG.defaults });
  });

  it("accepts only 2 or 3 dimensions", () => {
    expect(paramsFrom({ ...CONFIG.defaults, dim: 2 }).dim).toBe(2);
    expect(paramsFrom({ ...CONFIG.defaults, dim: 5 }).dim).toBe(2);
  });
});

describe("storedParams", () => {
  it("gives real data normal index settings, not the weak ones of the made-up points", () => {
    expect(storedParams({ ...DOCS, n_searched: 60_000 }, CONFIG)).toEqual({
      approx: "hnsw",
      ...CONFIG.stored_defaults,
    });
  });

  it("starts on the settings of the user's own database, within the limits", () => {
    const own = { ...DOCS, source_hnsw: { m: 24, ef_construction: 128 } };
    expect(storedParams(own, CONFIG)).toMatchObject({ m: 24, ef_construction: 128, ef_search: 100 });
    const high = { ...DOCS, source_hnsw: { m: 100, ef_construction: 4_000 } };
    expect(storedParams(high, CONFIG)).toMatchObject({ m: 64, ef_construction: 512 });
  });

  it("fits the settings to a small dataset", () => {
    // 1,000 vectors: at most 1,000 dots, and 25 cells of 39 vectors.
    const small = storedParams({ ...DOCS, n_searched: 1_000 }, CONFIG);
    expect(small).toMatchObject({ n_points: 1_000, nlist: 25, nprobe: 8, k: 10 });
    // 5 vectors: no more results than vectors, and the fewest dots the API lets a page ask for.
    expect(storedParams({ ...DOCS, n_searched: 5 }, CONFIG)).toMatchObject({ n_points: 100, k: 5, nlist: 1 });
  });
});

describe("consistent", () => {
  const params = { ...paramsFrom(CONFIG.defaults), nlist: 500 };

  it("caps the cells by the searched vectors, not by the dots, when they differ", () => {
    expect(consistent(params, 39).nlist).toBe(Math.floor(3_000 / 39));
    expect(consistent(params, 39, 100_000).nlist).toBe(500);
  });
});

describe("searchedVectors", () => {
  it("says all only when the search reads all", () => {
    const big = { ...DOCS, n_vectors: 150_000 };
    expect(searchedVectors({ ...big, n_searched: 150_000 })).toBe("all 150,000 vectors");
    expect(searchedVectors({ ...big, n_searched: 100_000 })).toBe("a sample of 100,000 of the 150,000 vectors");
  });
});
