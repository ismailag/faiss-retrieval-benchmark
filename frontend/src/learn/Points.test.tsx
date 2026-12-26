import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CONFIG, textOf } from "../playground/fixtures";
import { Points } from "./Points";

describe("Made-up points", () => {
  const html = renderToStaticMarkup(<Points config={CONFIG} />);

  it("offers both dimensions next to the views, and says how to search", () => {
    for (const word of ["Vector space", "Query details", "2-D", "3-D"]) expect(textOf(html)).toContain(word);
    expect(textOf(html)).toContain("To search, click a point or drag the query");
  });

  it("shows the frame of the map while the points load", () => {
    expect(html).toContain("skeleton-cloud");
    expect(textOf(html)).toContain("Loading the points");
  });
});
