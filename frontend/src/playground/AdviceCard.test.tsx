import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Advice, AdviceSetting, ConfigResponse } from "../api";
import { AdviceView, adviceLine, settingsFrom } from "./AdviceCard";
import type { Params } from "./params";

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
const PARAMS: Params = {
  approx: "ivf",
  dim: 2,
  seed: 7,
  n_points: 3_000,
  n_clusters: 12,
  spread: 0.15,
  k: 5,
  m: 3,
  ef_construction: 8,
  ef_search: 5,
  nlist: 32,
  nprobe: 1,
};
const measured = (median: number) => ({ median, min: median, max: median, values: [median] });
const HNSW: AdviceSetting = {
  label: "HNSW M=16 efC=40, efSearch 64",
  kind: "hnsw",
  hnsw: { m: 16, ef_construction: 40 },
  ivf: null,
  ef_search: 64,
  nprobe: null,
  recall_at_k: measured(0.97),
  p50_us: measured(120),
  size_bytes: 1e6,
  build_seconds: 1,
};
const IVF: AdviceSetting = {
  ...HNSW,
  label: "IVF nlist=64, nprobe 8",
  kind: "ivf",
  hnsw: null,
  ivf: { nlist: 64 },
  ef_search: null,
  nprobe: 8,
};
const ADVICE: Advice = {
  target_recall: 0.95,
  k: 10,
  n_base: 2_993,
  n_queries: 200,
  dim: 1_024,
  exact: { ...HNSW, label: "Flat (exact)", kind: "flat", hnsw: null, ef_search: null },
  fast: HNSW,
  fast_reason: "recall@10 0.970 (target 0.95).",
  best: "exact",
  best_reason: "Exact search misses nothing.",
};

const use = (fast: AdviceSetting, searched = 3_193) => settingsFrom(fast, 10, PARAMS, LIMITS, 39, searched);

describe("settingsFrom", () => {
  it("sets the index, its parameters and the k they were measured for", () => {
    expect(use(HNSW)).toEqual({ ...PARAMS, approx: "hnsw", k: 10, m: 16, ef_construction: 40, ef_search: 64 });
    expect(use(IVF)).toMatchObject({ approx: "ivf", k: 10, nlist: 64, nprobe: 8 });
  });

  it("refuses what the playground cannot search with", () => {
    expect(use({ ...HNSW, hnsw: { m: 64, ef_construction: 40 } })).toBeNull();
    expect(use({ ...IVF, ivf: { nlist: 1_024 } })).toBeNull();
    // 64 cells need 64 x 39 = 2,496 vectors: a smaller dataset would silently get fewer cells.
    expect(use(IVF, 2_400)).toBeNull();
  });

  it("counts the vectors that the search reads, not the dots on the map", () => {
    const cells = { ...IVF, ivf: { nlist: 256 } };
    expect(PARAMS.n_points).toBeLessThan(256 * 39);
    expect(use(cells, 20_000)).toMatchObject({ nlist: 256, n_points: PARAMS.n_points });
  });
});

const view = (advice: Advice, settings: Params | null = PARAMS, inUse = false) =>
  renderToStaticMarkup(<AdviceView advice={advice} settings={settings} inUse={inUse} onUse={() => {}} />);
const text = (html: string) =>
  html.replace(/<[^>]+>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ");

describe("adviceLine", () => {
  it("names the best index overall, also when that is exact search", () => {
    expect(adviceLine({ ...ADVICE, best: "fast" })).toBe("HNSW M=16 efC=40, efSearch 64");
    expect(adviceLine(ADVICE)).toBe("Exact search");
    expect(adviceLine({ ...ADVICE, best: "fast", fast: null })).toBe("Exact search");
  });

  it("tells a dataset without a measurement from an answer that is on its way", () => {
    expect(adviceLine(null)).toBe("Not measured yet");
    expect(adviceLine(undefined)).toBe("Loading…");
  });
});

describe("AdviceView", () => {
  it("says at once that its numbers are not those of the query on screen", () => {
    expect(text(view(ADVICE).split("<details")[0] ?? "")).toContain("Average over 200 queries, not this query.");
  });

  it("gives both answers with their reasons", () => {
    const shown = text(view(ADVICE));
    expect(shown).toMatch(/Best overall Exact search .*Exact search misses nothing\./);
    expect(shown).toMatch(/Best fast index HNSW M=16 efC=40, efSearch 64 .*recall@10 0\.970/);
  });

  it("names the fast index as the best one when it is", () => {
    expect(text(view({ ...ADVICE, best: "fast" }))).toContain("Best overall HNSW M=16 efC=40, efSearch 64");
  });

  it("says what was measured", () => {
    expect(text(view(ADVICE))).toContain("all 2,993 vectors with the dataset's own 200 queries");
  });

  it("does not promise the recall for a single question", () => {
    const shown = text(view(ADVICE));
    expect(shown).toContain("The recall is an average");
    expect(shown).toContain("one question can lose more texts");
    expect(shown).toContain("Only exact search never loses one");
  });

  it("folds how it was measured, but not an answer that no index is good enough", () => {
    const folded = (advice: Advice) => view(advice).split("<details")[1] ?? "";
    expect(folded(ADVICE)).toContain("recall@10 0.970");
    expect(folded(ADVICE)).toContain("The recall is an average");
    const none = { ...ADVICE, fast: null, fast_reason: "No HNSW or IVF setting reached it." };
    expect(folded(none)).not.toContain("No HNSW or IVF");
  });

  it("offers the settings only when the playground can use them", () => {
    expect(view(ADVICE)).not.toMatch(/<button[^>]* disabled/);
    expect(view(ADVICE, null)).toMatch(/<button[^>]* disabled/);
    expect(text(view(ADVICE, null))).toContain("outside the limits of the search settings");
    expect(text(view(ADVICE, PARAMS, true))).toContain("In use");
  });

  it("has no button when no fast index reached the target", () => {
    const none = view({ ...ADVICE, fast: null, fast_reason: "No HNSW or IVF setting reached it." });
    expect(none).not.toContain("<button");
    expect(text(none)).toContain("Best fast index None No HNSW or IVF setting reached it.");
  });
});
