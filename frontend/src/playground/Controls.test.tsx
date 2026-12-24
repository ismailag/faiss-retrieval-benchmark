import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Controls } from "./Controls";
import { CONFIG, textOf } from "./fixtures";
import { type ApproxIndex, paramsFrom } from "./params";

const controls = (approx: ApproxIndex) =>
  renderToStaticMarkup(
    <Controls params={{ ...paramsFrom(CONFIG.defaults), approx }} config={CONFIG} onChange={() => {}} />,
  );

describe("settings of the made-up points", () => {
  it("offer the point generator, both indexes and both dimensions", () => {
    const html = controls("hnsw");
    for (const id of ["n_points", "n_clusters", "spread", "seed", "k", "ef_search", "m", "ef_construction"]) {
      expect(html).toContain(`id="${id}"`);
    }
    for (const word of ["HNSW", "IVF", "2-D", "3-D"]) expect(textOf(html)).toContain(word);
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
