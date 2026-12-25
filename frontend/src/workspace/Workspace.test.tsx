import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { CONFIG, DOCS, NO_JOBS, textOf } from "../playground/fixtures";
import { Workspace, askState, moreTabs } from "./Workspace";

const LIVE = { host: "localhost:6333", problem: null };

describe("askState", () => {
  it("tells a question that is searched from one that has its answer", () => {
    expect(askState(true, false, true)).toBe("searching");
    expect(askState(true, true, false)).toBe("answered");
  });

  it("keeps the answer while the same question is searched with other settings", () => {
    expect(askState(true, true, true)).toBe("answered");
  });

  it("is idle without a question, and after a search that failed", () => {
    expect(askState(false, true, true)).toBe("idle");
    expect(askState(true, false, false)).toBe("idle");
  });
});

describe("moreTabs", () => {
  const names = (dataset: StoredDataset, searched: boolean, chosen: boolean) =>
    moreTabs(dataset, searched, chosen).map((tab) => tab.name);

  it("offers only what can be used now", () => {
    expect(names({ ...DOCS, live: LIVE }, false, false)).toEqual(["Map quality"]);
    expect(names({ ...DOCS, live: LIVE }, true, true)).toEqual([
      "Your real database",
      "Numbers of this search",
      "Map quality",
    ]);
  });

  it("does not test the real database with a search that the user did not choose", () => {
    expect(names({ ...DOCS, live: LIVE }, true, false)).not.toContain("Your real database");
  });

  it("says nothing about a real database that cannot be tested", () => {
    expect(names(DOCS, true, true)).not.toContain("Your real database");
    const problem = { host: "localhost:6333", problem: "the copy has other vectors" };
    expect(names({ ...DOCS, live: problem }, true, true)).not.toContain("Your real database");
  });
});

describe("Workspace", () => {
  const page = (dataset: StoredDataset = DOCS) =>
    renderToStaticMarkup(<Workspace dataset={dataset} config={CONFIG} jobs={NO_JOBS} taken={["docs"]} />);
  const inOrder = (html: string, ...words: string[]) => {
    const places = words.map((word) => textOf(html).indexOf(word));
    expect(places, words.join(", ")).not.toContain(-1);
    expect(places).toEqual([...places].sort((a, b) => a - b));
  };

  it("has the question, the texts and the settings first, then the map and the rest", () => {
    inOrder(page(), "docs", "4,800 vectors", "Ask your data", "Texts", "Settings", "Best settings", "Show the map", "More Map quality");
  });

  it("keeps the map closed, and draws nothing, until it is opened", () => {
    expect(page()).not.toMatch(/<details[^>]* open/);
    expect(textOf(page())).not.toContain("Drawing the t-SNE map");
  });

  it("opens the map of data without text: a spot is the only way to search it", () => {
    const html = page({ ...DOCS, has_text: false, question_model: null });
    expect(html).toMatch(/<details[^>]* open/);
    inOrder(html, "Show the map", "Drawing the t-SNE map", "Settings");
    expect(textOf(html)).not.toContain("Your best texts");
  });

  it("says where the texts will stand before the first question", () => {
    expect(textOf(page())).toContain("Your best texts come here");
  });

  it("asks for the question model only when there is text and no model yet", () => {
    const missing = page({ ...DOCS, question_model: null });
    expect(missing).toContain("Which model made these vectors?");
    expect(textOf(missing)).not.toContain("Your best texts");
    expect(page()).not.toContain("Which model made these vectors?");
    expect(page({ ...DOCS, has_text: false, question_model: null })).not.toContain("Which model made these vectors?");
  });
});
