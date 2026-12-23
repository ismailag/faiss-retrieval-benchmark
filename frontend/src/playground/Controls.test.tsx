import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ConfigResponse } from "../api";
import { Controls, paramsFrom, searchedVectors } from "./Controls";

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

const LIMITS: ConfigResponse["limits"] = {
  n_points: { min: 100, max: 10_000 },
  n_clusters: { min: 1, max: 30 },
  spread: { min: 0.02, max: 1 },
  k: { min: 1, max: 50 },
  m: { min: 2, max: 32 },
  ef_construction: { min: 2, max: 200 },
  ef_search: { min: 1, max: 512 },
  nlist: { min: 1, max: 256 },
  nprobe: { min: 1, max: 256 },
};

function controls(source: string | null, projection = false): string {
  return renderToStaticMarkup(
    <Controls
      params={paramsFrom(DEFAULTS)}
      limits={LIMITS}
      minPointsPerCell={39}
      dimensions={[2, 3]}
      onChange={() => {}}
      datasets={[{ name: "glove", dim: 100, n_base: 4_600, n_queries: 200, n_vectors: 4_800, n_searched: 4_800, has_text: false, can_ask: false }]}
      source={source}
      onSource={() => {}}
      projection={projection}
    />,
  );
}

describe("dataset choice", () => {
  it("offers synthetic data and every stored dataset", () => {
    const html = controls(null);
    expect(html).toContain("Synthetic clusters (seeded)");
    expect(html).toContain("glove · 100-D · 4,800 vectors");
    expect(html).toContain('id="n_clusters"');
    expect(html).toContain('id="spread"');
  });

  it("hides the synthetic generator's sliders for a stored dataset and caps the points", () => {
    const html = controls("glove");
    expect(html).not.toContain('id="n_clusters"');
    expect(html).not.toContain('id="spread"');
    expect(html).toMatch(/id="n_points"[^>]*max="4800"/);
  });
});

describe("searchedVectors", () => {
  const big = { name: "big", dim: 8, n_base: 149_000, n_queries: 1_000, n_vectors: 150_000, has_text: true, can_ask: false };

  it("says all only when the search reads all", () => {
    expect(searchedVectors({ ...big, n_searched: 150_000 })).toBe("all 150,000 vectors");
    expect(searchedVectors({ ...big, n_searched: 100_000 })).toBe("a sample of 100,000 of the 150,000 vectors");
  });
});

describe("controls of the projection mode", () => {
  it("keep the dataset and the dimension, and drop the index and the search", () => {
    const html = controls("glove", true);
    for (const kept of ['id="source"', 'id="n_points"', 'id="seed"', "2-D", "3-D"]) expect(html).toContain(kept);
    for (const gone of ["HNSW", "IVF", 'id="k"', 'id="ef_search"', 'id="m"']) expect(html).not.toContain(gone);
  });

  it("are not hidden in the retrieval mode", () => {
    const html = controls("glove");
    for (const shown of ["HNSW", 'id="k"', 'id="ef_search"', 'id="m"']) expect(html).toContain(shown);
  });
});
