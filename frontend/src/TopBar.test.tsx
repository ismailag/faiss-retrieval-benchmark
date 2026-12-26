import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "./api";
import { TopBar } from "./TopBar";
import { DOCS, textOf } from "./playground/fixtures";
import { type Route, datasetOf } from "./route";

const NOTES: StoredDataset = { ...DOCS, name: "notes" };
const GLOVE: StoredDataset = { ...DOCS, name: "glove", public: true };
const ALL = [DOCS, NOTES, GLOVE];
const bar = (route: Route, datasets: StoredDataset[] = ALL) =>
  renderToStaticMarkup(<TopBar route={route} datasets={datasets} />);
const chosen = (html: string) => /<option[^>]*selected=""[^>]*>(.*?)<\/option>/.exec(html)?.[1];

describe("the top bar", () => {
  it("has the three pages and marks the one on screen", () => {
    const current = (route: Route) => /aria-current="page"[^>]*>(.*?)</.exec(bar(route))?.[1];
    expect(current({ page: "data", dataset: null })).toBe("Explore");
    expect(current({ page: "connect" })).toBe("Explore");
    expect(current({ page: "learn", topic: "benchmarks" })).toBe("Benchmark");
    expect(current({ page: "learn", topic: "points" })).toBe("Learn");
    expect(current({ page: "learn", topic: "public", dataset: null })).toBe("Learn");
    expect(bar({ page: "connect" })).toContain('href="#/learn/benchmarks"');
  });

  it("names the dataset on screen and its size, and offers the others", () => {
    const html = bar({ page: "data", dataset: "notes" });
    expect(chosen(html)).toBe("notes");
    expect(textOf(html)).toContain("4,800 vectors · 1,024 dimensions");
    expect(html).toContain(">docs</option>");
    expect(html).not.toContain(">glove</option>");
  });

  it("leads to the whole list and to new data", () => {
    const html = bar({ page: "data", dataset: "docs" });
    expect(html).toContain(">All your data</option>");
    expect(html).toContain(">Connect data…</option>");
  });

  it("offers the public datasets on their own page only", () => {
    const html = bar({ page: "learn", topic: "public", dataset: null });
    expect(chosen(html)).toBe("glove");
    expect(html).not.toContain(">docs</option>");
    expect(html).not.toContain(">All your data</option>");
  });

  it("has no choice of data where no dataset is open", () => {
    for (const route of [{ page: "data", dataset: null }, { page: "connect" }, { page: "learn", topic: "points" }] as Route[]) {
      expect(bar(route)).not.toContain("<select");
    }
  });
});

describe("datasetOf", () => {
  it("is the one in the address; for public data, else the first", () => {
    expect(datasetOf({ page: "data", dataset: "notes" }, ALL)).toBe(NOTES);
    expect(datasetOf({ page: "data", dataset: "gone" }, ALL)).toBeUndefined();
    expect(datasetOf({ page: "learn", topic: "public", dataset: null }, ALL)).toBe(GLOVE);
    expect(datasetOf({ page: "learn", topic: "points" }, ALL)).toBeUndefined();
  });
});
