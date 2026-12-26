import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SpaceSkeleton } from "./SpaceSkeleton";
import { textOf } from "../fixtures";
import VectorSpace from "./VectorSpace";

describe("vector space skeleton", () => {
  const html = renderToStaticMarkup(<SpaceSkeleton message="Drawing the t-SNE map of glove." />);

  it("keeps the vector space's frame, marked busy", () => {
    expect(html).toContain('aria-busy="true"');
    expect(html).toContain("Vector space");
    expect(html).toContain("Exact search");
    expect(html).toContain("Approximate search");
  });

  it("says what is loading, over the place of the map, and that it works", () => {
    const status = /<p[^>]*role="status".*?<\/p>/.exec(html)?.[0] ?? "";
    expect(textOf(status)).toContain("Drawing the t-SNE map of glove.");
    expect(status).toContain('class="spinner"');
    expect(html.indexOf("space-stage")).toBeLessThan(html.indexOf(status));
  });

  it("hides the placeholder shapes from screen readers", () => {
    expect(html.match(/class="skeleton-cloud"/g)).toHaveLength(2);
    expect(html).not.toMatch(/class="skeleton-cloud"(?![^>]*aria-hidden)/);
  });
});

describe("vector space while a new map is drawn", () => {
  const props = {
    dim: 2 as const,
    points: { points: [[0, 0]] },
    map: "glove:2",
    camera: { current: null },
    metric: "cosine" as const,
    result: undefined,
    pending: false,
    query: [0, 0],
    approx: { index: "IndexHNSWFlat", detail: "" },
    hidden: new Set<never>(),
    sync: true,
    onSync: () => {},
    onQuery: () => {},
    highlight: null,
    onHover: () => {},
  };

  it("dims the old map and says that a new one is coming", () => {
    const html = renderToStaticMarkup(<VectorSpace {...props} waiting="Drawing the new t-SNE map…" />);
    expect(html).toContain("data-redrawing");
    const status = /<p[^>]*role="status".*?<\/p>/.exec(html)?.[0] ?? "";
    expect(textOf(status)).toContain("Drawing the new t-SNE map…");
    expect(status).toContain('class="spinner"');
  });

  it("shows no such label otherwise", () => {
    const html = renderToStaticMarkup(<VectorSpace {...props} />);
    expect(html).not.toContain("data-redrawing");
    expect(html).not.toContain('role="status"');
  });
});
