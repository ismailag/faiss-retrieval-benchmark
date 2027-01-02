import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { CONFIG, DOCS, NO_JOBS, textOf } from "../playground/fixtures";
import { askState, sourceOf, viewsOf, Workspace } from "./Workspace";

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

describe("viewsOf", () => {
  const names = (dataset: StoredDataset, chosen: boolean) => viewsOf(dataset, chosen).map((view) => view.name);

  it("starts with the one map, and offers the comparison next to it", () => {
    expect(names(DOCS, false)).toEqual(["Projection", "Compare"]);
  });

  it("offers only what can be used now", () => {
    expect(names({ ...DOCS, live: LIVE }, false)).toEqual(["Projection", "Compare"]);
    expect(names({ ...DOCS, live: LIVE }, true)).toEqual(["Projection", "Compare", "Live database"]);
  });

  it("says nothing about a real database that cannot be tested", () => {
    expect(names(DOCS, true)).not.toContain("Live database");
    const problem = { host: "localhost:6333", problem: "the copy has other vectors" };
    expect(names({ ...DOCS, live: problem }, true)).not.toContain("Live database");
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

  it("has the search and the map in the main part, then the settings and the chunks", () => {
    inOrder(
      page(),
      "docs",
      "Search",
      "Recall@10",
      "Vector space",
      "Projection",
      "Compare",
      "Retrieval",
      "Advanced settings",
      "Recommended settings",
      "Relevance",
      "Retrieved chunks",
    );
  });

  it("has relevance switched off at first, and only for data that takes questions", () => {
    const part = (dataset?: StoredDataset) => /Relevance (\S+)/.exec(textOf(page(dataset)))?.[1];
    expect(part()).toBe("Off");
    expect(part({ ...DOCS, has_text: false, question_model: null })).toBeUndefined();
    expect(part({ ...DOCS, question_model: null })).toBeUndefined();
    expect(textOf(page())).toContain("Nothing leaves this computer.");
  });

  it("opens on the one map, not on the comparison", () => {
    expect(page()).toMatch(/aria-pressed="true"[^>]*>Projection</);
    expect(page()).toMatch(/aria-pressed="false"[^>]*>Compare</);
    expect(page().match(/skeleton-view/g)).toHaveLength(1);
  });

  it("draws the map at once, and says so while it is on its way", () => {
    for (const dataset of [DOCS, { ...DOCS, has_text: false, question_model: null }]) {
      expect(textOf(page(dataset))).toContain("Drawing the t-SNE map of docs");
      expect(page(dataset)).toContain("skeleton-cloud");
    }
  });

  it("keeps the parts for experts closed", () => {
    expect(page()).not.toMatch(/<details[^>]* open/);
  });

  it("asks for a spot, not for a question, when the data holds no text", () => {
    const html = textOf(page({ ...DOCS, has_text: false, question_model: null }));
    expect(html).toContain("To search, pick a dot on the map");
    expect(html).not.toContain("Your best texts");
  });

  it("says where the chunks will stand before the first question", () => {
    expect(textOf(page())).toContain("nearest chunks appear here after a search");
  });

  it("asks for the question model only when there is text and no model yet", () => {
    const missing = page({ ...DOCS, question_model: null });
    expect(missing).toContain("Which model made these vectors?");
    expect(textOf(missing)).not.toContain("Your best texts");
    expect(page()).not.toContain("Which model made these vectors?");
    expect(page({ ...DOCS, has_text: false, question_model: null })).not.toContain("Which model made these vectors?");
  });
});

describe("sourceOf", () => {
  it("names what the numbers are for, also when the page picked it", () => {
    expect(sourceOf(true, false)).toBe("Your question");
    expect(sourceOf(false, true)).toBe("The spot you picked");
    expect(sourceOf(false, false)).toBe("The first dot of the map");
  });
});
