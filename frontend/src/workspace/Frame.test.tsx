import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Frame } from "./Frame";

describe("Frame", () => {
  const html = renderToStaticMarkup(
    <Frame title="docs" about="4,800 vectors" search="SEARCH" metrics="METRICS" stage="STAGE" settings="SETTINGS" results="RESULTS" />,
  );

  it("reads from the search over the map to the settings and the results", () => {
    const places = ["docs", "4,800 vectors", "SEARCH", "METRICS", "STAGE", "SETTINGS", "RESULTS"].map((w) => html.indexOf(w));
    expect(places).not.toContain(-1);
    expect(places).toEqual([...places].sort((a, b) => a - b));
  });

  it("keeps the settings and the results in one named side panel, next to the map", () => {
    const side = /<aside[^>]*aria-label="Settings and results"[^>]*>.*<\/aside>/.exec(html)?.[0] ?? "";
    expect(side).toContain("SETTINGS");
    expect(side).toContain("RESULTS");
    expect(side).not.toContain("STAGE");
  });
});
