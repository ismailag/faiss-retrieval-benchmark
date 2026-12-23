import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { CONFIG, DOCS, NO_JOBS, textOf } from "../playground/fixtures";
import { MapSwitch, Workspace, askState } from "./Workspace";

describe("map switch", () => {
  it("offers the search and the map quality, and marks the one in use", () => {
    const html = renderToStaticMarkup(<MapSwitch mode="quality" onMode={() => {}} />);
    expect(html).toMatch(/aria-pressed="false">Search</);
    expect(html).toMatch(/aria-pressed="true">Map quality</);
  });
});

describe("askState", () => {
  const running = { pending: true, loading: true };

  it("tells a question that waits for the map from one that is searched", () => {
    expect(askState(true, false, running)).toBe("drawing");
    expect(askState(true, true, running)).toBe("searching");
    expect(askState(true, true, { pending: false, loading: false })).toBe("answered");
  });

  it("is idle without a question, and after a search that failed", () => {
    expect(askState(false, false, running)).toBe("idle");
    expect(askState(true, true, { pending: true, loading: false })).toBe("idle");
  });
});

describe("Workspace", () => {
  const page = (dataset: StoredDataset = DOCS) =>
    renderToStaticMarkup(<Workspace dataset={dataset} config={CONFIG} jobs={NO_JOBS} taken={["docs"]} />);

  it("puts the question first, then the search settings, the advice and the map", () => {
    const shown = textOf(page());
    const order = ["docs", "4,800 vectors", "Ask your data", "Rebuild the index", "Which index", "Map quality"];
    const places = order.map((words) => shown.indexOf(words));
    expect(places).not.toContain(-1);
    expect(places).toEqual([...places].sort((a, b) => a - b));
  });

  it("shows no texts before the first question or click", () => {
    expect(page()).not.toContain("Texts found");
  });

  it("asks for the question model only when there is text and no model yet", () => {
    expect(page({ ...DOCS, question_model: null })).toContain("Which model made these vectors?");
    expect(page()).not.toContain("Which model made these vectors?");
    expect(page({ ...DOCS, has_text: false, question_model: null })).not.toContain("Which model made these vectors?");
  });
});
