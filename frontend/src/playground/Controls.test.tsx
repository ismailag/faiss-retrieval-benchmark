import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Controls, typedValue } from "./Controls";
import { CONFIG, textOf } from "./fixtures";
import { type ApproxIndex, paramsFrom } from "./params";

const controls = (approx: ApproxIndex) =>
  renderToStaticMarkup(
    <Controls params={{ ...paramsFrom(CONFIG.defaults), approx }} config={CONFIG} onChange={() => {}} />,
  );

describe("settings of the made-up points", () => {
  it("offer the point generator and both indexes", () => {
    const html = controls("hnsw");
    for (const id of ["n_points", "n_clusters", "spread", "seed", "k", "ef_search", "m", "ef_construction"]) {
      expect(html).toContain(`id="${id}"`);
    }
    for (const word of ["HNSW", "IVF"]) expect(textOf(html)).toContain(word);
  });

  it("say what a short name stands for", () => {
    expect(controls("ivf")).toMatch(/<label[^>]*title="Cells that a search scans"[^>]*>nprobe</);
    expect(controls("ivf")).toMatch(/<label[^>]*title="Cells of the index"[^>]*>nlist</);
    expect(controls("hnsw")).toMatch(/<label[^>]*title="Links of each node of the graph"[^>]*>M</);
  });

  it("have no rebuild button: the index is built again for every search", () => {
    expect(controls("hnsw")).not.toContain("Rebuild the index");
    expect(controls("hnsw")).toContain("rebuilt per change");
    expect(controls("ivf")).toContain("retrained per change");
  });

  it("offer as many cells as the points allow", () => {
    expect(controls("ivf")).toMatch(/id="nlist"[^>]*max="76"/);
  });
});

describe("the number field of a slider", () => {
  it("takes a number inside the limits as it is", () => {
    expect(typedValue("64", { lower: 10, upper: 512, step: 1 })).toBe(64);
    expect(typedValue(" 0.15 ", { lower: 0.02, upper: 1, step: 0.01 })).toBe(0.15);
  });

  it("moves a number outside the limits to the nearest one", () => {
    expect(typedValue("9999", { lower: 10, upper: 512, step: 1 })).toBe(512);
    expect(typedValue("-3", { lower: 10, upper: 512, step: 1 })).toBe(10);
  });

  it("rounds to what the setting can hold, not to the steps of the slider", () => {
    expect(typedValue("12.6", { lower: 1, upper: 50, step: 1 })).toBe(13);
    expect(typedValue("1234", { lower: 100, upper: 10_000, step: 100 })).toBe(1_234);
    expect(typedValue("0.1234", { lower: 0.02, upper: 1, step: 0.01 })).toBe(0.12);
  });

  it("changes nothing when the text is no number", () => {
    for (const text of ["", "  ", "abc", "1e", "Infinity"]) {
      expect(typedValue(text, { lower: 1, upper: 50, step: 1 }), text).toBeNull();
    }
  });

  it("stands next to its slider, with the same value and a name of its own", () => {
    const html = controls("hnsw");
    expect(html).toMatch(/<input[^>]*id="k"[^>]*type="range"[^>]*value="10"/);
    expect(html).toMatch(/<input[^>]*aria-label="Top K, exact value"[^>]*value="10"/);
  });
});
