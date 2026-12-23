import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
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
  it("puts the question first, then the search settings, the advice and the map", () => {
    const shown = textOf(renderToStaticMarkup(<Workspace dataset={DOCS} config={CONFIG} jobs={NO_JOBS} />));
    const order = ["docs", "4,800 vectors", "Ask your data", "Rebuild the index", "Which index", "Map quality"];
    const places = order.map((words) => shown.indexOf(words));
    expect(places).not.toContain(-1);
    expect(places).toEqual([...places].sort((a, b) => a - b));
  });

  it("shows no texts before the first question or click", () => {
    expect(renderToStaticMarkup(<Workspace dataset={DOCS} config={CONFIG} jobs={NO_JOBS} />)).not.toContain("Texts found");
  });
});
