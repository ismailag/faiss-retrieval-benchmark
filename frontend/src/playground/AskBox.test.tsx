import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { AskBox, type AskState } from "./AskBox";
import { DOCS, textOf } from "./fixtures";

const OWN: StoredDataset = { ...DOCS, question_model: { name: "my-model", host: "llm.example:8443" } };
const OTHER_MODEL: StoredDataset = { ...DOCS, dim: 384, question_model: null };
const NO_TEXT: StoredDataset = { ...DOCS, name: "glove", has_text: false, question_model: null };

const box = (state: AskState, dataset = DOCS, more: { warning?: string; error?: string } = {}) =>
  renderToStaticMarkup(<AskBox dataset={dataset} state={state} onAsk={() => {}} onChangeModel={() => {}} {...more} />);

describe("AskBox", () => {
  it("cannot send an empty question", () => {
    expect(box("idle")).toMatch(/<button[^>]* disabled/);
    expect(box("idle")).not.toMatch(/<input[^>]* disabled/);
  });

  it("says that the point on the map is approximate and the search is not", () => {
    expect(box("answered")).toContain("about where your question lies");
    expect(box("answered")).toContain("not its place on the map");
    expect(box("idle")).not.toContain("about where your question lies");
  });

  it("warns when no text is close to an answered question, and only then", () => {
    expect(box("answered", DOCS, { warning: "No text is close." })).toContain("No text is close.");
    expect(box("searching", DOCS, { warning: "No text is close." })).not.toContain("No text is close.");
  });

  it("says why there is no answer", () => {
    expect(textOf(box("idle", OWN, { error: "cannot reach llm.example" }))).toContain(
      "No answer: cannot reach llm.example",
    );
  });

  it("takes the key again only when a question to the user's own model failed", () => {
    expect(textOf(box("idle", OWN, { error: "needs an API key" }))).toContain("API key for llm.example:8443");
    expect(box("idle", OWN)).not.toContain("API key");
    expect(box("idle", DOCS, { error: "out of memory" })).not.toContain("API key");
  });

  it("shows that it works while the user waits, and only then", () => {
    for (const state of ["drawing", "searching"] as const) expect(box(state)).toContain('class="spinner"');
    for (const state of ["idle", "answered"] as const) expect(box(state)).not.toContain("spinner");
  });

  it("says why the first question is slow", () => {
    expect(box("searching")).toContain("loads the model");
    expect(box("drawing")).toContain("The map of this data is drawn first");
  });
});

describe("AskBox with the user's own model", () => {
  it("says where the question goes, before and while it is sent", () => {
    expect(textOf(box("idle", OWN))).toContain(
      "Your question goes to llm.example:8443, where my-model turns it into a vector",
    );
    expect(textOf(box("searching", OWN))).toContain("Your question went to llm.example:8443");
  });

  it("never says that nothing leaves this computer", () => {
    for (const state of ["idle", "drawing", "searching", "answered"] as const) {
      expect(box(state, OWN)).not.toContain("Nothing leaves");
      expect(box(state, OWN)).not.toContain("BGE-M3");
    }
    expect(box("idle")).toContain("Nothing leaves this computer");
  });
});

describe("AskBox on a dataset that takes no questions", () => {
  it("stays on screen, but the field and the Ask button are off", () => {
    const html = box("idle", OTHER_MODEL);
    expect(textOf(html)).toContain("Ask your data a question");
    expect(html).toMatch(/<input[^>]* disabled/);
    expect(html).toMatch(/<button type="submit"[^>]* disabled/);
    expect(html).not.toContain("press Enter");
  });

  it("tells a missing model from a missing text", () => {
    expect(textOf(box("idle", OTHER_MODEL))).toContain("First set the model that made its vectors");
    expect(textOf(box("idle", NO_TEXT))).toContain("holds no text");
    expect(textOf(box("idle", NO_TEXT))).not.toContain("model");
  });
});
