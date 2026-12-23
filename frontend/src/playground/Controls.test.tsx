import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ConfigResponse, StoredDataset } from "../api";
import { Controls, consistent, paramsFor, paramsFrom, searchedVectors } from "./Controls";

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

const CONFIG: ConfigResponse = {
  defaults: DEFAULTS,
  limits: LIMITS,
  stored_defaults: { ...DEFAULTS, m: 16, ef_construction: 100, ef_search: 100, nlist: 64, nprobe: 8 },
  stored_limits: { ...LIMITS, nlist: { min: 1, max: 1_024 } },
  metric: "l2",
  timing_repeats: 25,
  min_points_per_cell: 39,
  dimensions: [2, 3],
};
const stored = (name: string, n_searched: number): StoredDataset => ({
  name,
  dim: 100,
  n_base: n_searched,
  n_queries: 10,
  n_vectors: n_searched,
  n_searched,
  public: false, source_hnsw: null, has_text: true,
  question_model: { name: "bge-m3-int8", host: null },
});

describe("paramsFor", () => {
  const synthetic = paramsFrom(DEFAULTS);
  const glove = stored("glove", 60_000);

  it("gives real data normal index settings, and keeps the view", () => {
    const next = paramsFor(glove, undefined, { ...synthetic, dim: 2, seed: 9, k: 20 }, CONFIG);
    expect(next).toMatchObject({ m: 16, ef_construction: 100, ef_search: 100, nlist: 64, nprobe: 8 });
    expect(next).toMatchObject({ dim: 2, seed: 9, k: 20, n_points: 3_000 });
  });

  it("starts on the settings of the user's own database, within the limits", () => {
    const own = { ...glove, source_hnsw: { m: 24, ef_construction: 128 } };
    expect(paramsFor(own, undefined, synthetic, CONFIG)).toMatchObject({ m: 24, ef_construction: 128, ef_search: 100 });
    const high = { ...glove, source_hnsw: { m: 100, ef_construction: 4_000 } };
    expect(paramsFor(high, undefined, synthetic, CONFIG)).toMatchObject({ m: 32, ef_construction: 200 });
  });

  it("goes back to the weak graph for synthetic data", () => {
    const onGlove = paramsFor(glove, undefined, synthetic, CONFIG);
    expect(paramsFor(undefined, glove, onGlove, CONFIG)).toEqual(synthetic);
  });

  it("keeps the user's settings between two stored datasets", () => {
    const mine = { ...paramsFor(glove, undefined, synthetic, CONFIG), m: 32, ef_search: 200 };
    expect(paramsFor(stored("wiki", 50_000), glove, mine, CONFIG)).toEqual(mine);
  });

  it("fits the settings to a small dataset", () => {
    // 1,000 vectors: at most 1,000 dots, and 25 cells of 39 vectors.
    const next = paramsFor(stored("tiny", 1_000), undefined, synthetic, CONFIG);
    expect(next).toMatchObject({ n_points: 1_000, nlist: 25, nprobe: 8 });
  });
});

describe("consistent", () => {
  const params = { ...paramsFrom(DEFAULTS), nlist: 500 };

  it("caps the cells by the searched vectors, not by the dots, when they differ", () => {
    expect(consistent(params, 39).nlist).toBe(Math.floor(3_000 / 39));
    expect(consistent(params, 39, 100_000).nlist).toBe(500);
  });
});

function controls(source: string | null, projection = false, approx: "hnsw" | "ivf" = "hnsw"): string {
  return renderToStaticMarkup(
    <Controls
      params={{ ...paramsFrom(DEFAULTS), approx }}
      limits={LIMITS}
      minPointsPerCell={39}
      dimensions={[2, 3]}
      onChange={() => {}}
      datasets={[{ name: "glove", dim: 100, n_base: 4_600, n_queries: 200, n_vectors: 4_800, n_searched: 4_800, public: false, source_hnsw: null, has_text: false, question_model: null }]}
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

describe("rebuild button", () => {
  it("holds back a stored dataset's build settings until it is pressed", () => {
    expect(controls("glove")).toMatch(/<button[^>]*disabled[^>]*>Rebuild the index</);
    expect(controls("glove", false, "ivf")).toMatch(/<button[^>]*disabled[^>]*>Rebuild the index</);
    expect(controls("glove")).not.toContain("rebuilt per change");
  });

  it("is not there for synthetic points, whose index is rebuilt for every search", () => {
    expect(controls(null)).not.toContain("Rebuild the index");
    expect(controls(null)).toContain("rebuilt per change");
  });

  it("offers as many cells as the searched vectors allow", () => {
    expect(controls("glove", false, "ivf")).toMatch(/id="nlist"[^>]*max="123"/);
    expect(controls(null, false, "ivf")).toMatch(/id="nlist"[^>]*max="76"/);
  });
});

describe("searchedVectors", () => {
  const big = { name: "big", dim: 8, n_base: 149_000, n_queries: 1_000, n_vectors: 150_000, public: false, source_hnsw: null, has_text: true, question_model: null };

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
