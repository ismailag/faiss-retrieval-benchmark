import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { CONFIG, DOCS, textOf } from "../playground/fixtures";
import { type ApproxIndex, storedParams } from "../playground/params";
import { SearchSettings } from "./SearchSettings";

const props = (dataset: StoredDataset, approx: ApproxIndex = "hnsw") => ({
  dataset,
  params: { ...storedParams(dataset, CONFIG), approx },
  config: CONFIG,
  onChange: () => {},
});
const search = (dataset: StoredDataset, approx?: ApproxIndex, searching = false) =>
  renderToStaticMarkup(<SearchSettings {...props(dataset, approx)} searching={searching} />);

describe("SearchSettings", () => {
  it("holds back the build settings until the button is pressed", () => {
    for (const approx of ["hnsw", "ivf"] as const) {
      expect(search(DOCS, approx)).toMatch(/<button[^>]*disabled[^>]*>Rebuild the index</);
    }
  });

  it("shows next to the button that a search with these settings runs", () => {
    expect(textOf(search(DOCS, "hnsw", true))).toContain("Searching with these settings");
    expect(textOf(search(DOCS, "hnsw"))).not.toContain("Searching with these settings");
  });

  it("offers as many cells as the searched vectors allow, not the dots on the map", () => {
    expect(search(DOCS, "ivf")).toMatch(/id="nlist"[^>]*max="123"/);
  });

  it("says how many vectors a search reads", () => {
    expect(textOf(search(DOCS))).toContain("The search reads all 4,800 vectors of docs, in all 1,024 dimensions");
    const big = { ...DOCS, n_vectors: 150_000, n_searched: 100_000 };
    expect(textOf(search(big))).toContain("reads a sample of 100,000 of the 150,000 vectors");
  });

  it("shows the two settings that work at once, and folds the ones that build an index", () => {
    const [atOnce, folded] = search(DOCS).split("<details") as [string, string];
    expect(atOnce).toContain('id="k"');
    expect(atOnce).toContain('id="ef_search"');
    expect(folded).toContain('id="m"');
    expect(folded).toContain("Rebuild the index");
    expect(atOnce).not.toContain("Rebuild the index");
  });

  it("offers the choice of the index before its settings, outside the fold", () => {
    const atOnce = textOf(search(DOCS).split("<details")[0] ?? "");
    expect(atOnce.indexOf("HNSW")).toBeGreaterThan(-1);
    expect(atOnce.indexOf("IVF Flat")).toBeGreaterThan(-1);
    expect(atOnce.indexOf("IVF Flat")).toBeLessThan(atOnce.indexOf("Top K"));
  });

  it("names the index in use without opening the fold", () => {
    const chosen = (approx: ApproxIndex) =>
      textOf(/<option[^>]*selected=""[^>]*>.*?<\/option>/.exec(search(DOCS, approx).split("<details")[0] ?? "")?.[0] ?? "");
    const summary = (approx: ApproxIndex) => textOf(/<summary>.*?<\/summary>/.exec(search(DOCS, approx))?.[0] ?? "");
    const { m, ef_construction, nlist } = props(DOCS).params;
    expect(chosen("hnsw").trim()).toBe("HNSW");
    expect(summary("hnsw")).toContain(`M ${m} · efConstruction ${ef_construction}`);
    expect(chosen("ivf").trim()).toBe("IVF Flat");
    expect(summary("ivf")).toContain(`nlist ${nlist}`);
  });

  it("asks a tiny dataset for no more results than it has vectors, and offers it no cells", () => {
    const tiny = { ...DOCS, n_vectors: 12, n_searched: 12 };
    expect(search(tiny)).toMatch(/id="k"[^>]*max="12"/);
    expect(search(tiny)).toMatch(/<option[^>]*disabled=""[^>]*>IVF Flat/);
    expect(search(DOCS)).not.toMatch(/<option[^>]*disabled=""[^>]*>IVF Flat/);
  });
});

describe("the sample that the map draws", () => {
  it("offers at most one dot for each searched vector", () => {
    expect(search(DOCS)).toMatch(/id="n_points"[^>]*max="4800"/);
  });

  it("has no choice of dots when the map draws them all anyway", () => {
    expect(search({ ...DOCS, n_vectors: 90, n_searched: 90 })).not.toContain('id="n_points"');
  });
});
