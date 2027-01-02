import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { AskBox, type AskState } from "./AskBox";
import { DOCS, textOf } from "./fixtures";

const OWN: StoredDataset = { ...DOCS, question_model: { name: "my-model", host: "llm.example:8443" } };
const OTHER_MODEL: StoredDataset = { ...DOCS, dim: 384, question_model: null };
const NO_TEXT: StoredDataset = { ...DOCS, name: "glove", has_text: false, question_model: null };

const box = (state: AskState, dataset = DOCS, more: { error?: string; rater?: string } = {}) =>
  renderToStaticMarkup(<AskBox dataset={dataset} state={state} onAsk={() => {}} onChangeModel={() => {}} {...more} />);

describe("AskBox", () => {
  it("cannot send an empty question", () => {
    // The browser sends no form with an empty field, or with one that has only spaces.
    const field = /<input[^>]*>/.exec(box("idle"))?.[0] ?? "";
    expect(field).toContain(' required=""');
    const pattern = new RegExp(`^(?:${/pattern="([^"]*)"/.exec(field)?.[1]})$`);
    expect(["   ", "rivers", " where? "].map((text) => pattern.test(text))).toEqual([false, true, true]);
    expect(field).not.toContain(" disabled");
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
    expect(box("searching")).toContain('class="spinner"');
    for (const state of ["idle", "answered"] as const) expect(box(state)).not.toContain("spinner");
  });

  it("says why the first question is slow", () => {
    expect(box("searching")).toContain("loads the model");
  });
});

describe("AskBox with the user's own model", () => {
  it("says where the question goes, before and while it is sent", () => {
    expect(textOf(box("idle", OWN))).toContain(
      "Your question goes to llm.example:8443, where my-model turns it into a vector",
    );
    expect(textOf(box("searching", OWN))).toContain("Your question went to llm.example:8443");
  });

  it("says that a question goes there more than once", () => {
    expect(textOf(box("idle", OWN))).toContain("again when you change a setting, and when the map is ready");
    expect(textOf(box("idle"))).not.toContain("again when");
  });

  it("never says that nothing leaves this computer", () => {
    for (const state of ["idle", "searching", "answered"] as const) {
      expect(box(state, OWN)).not.toContain("Nothing leaves");
      expect(box(state, OWN)).not.toContain("BGE-M3");
    }
    expect(box("idle")).toContain("Nothing leaves this computer");
  });
});

describe("AskBox while the relevance of chunks is on", () => {
  const rater = "api.cloudflare.com";

  it("says that the question and the chunks leave this computer, and never the opposite", () => {
    expect(textOf(box("idle", DOCS, { rater }))).toContain(
      "Your question and the found chunks go to api.cloudflare.com, which rates them. The search itself runs on this computer.",
    );
    for (const state of ["idle", "searching", "answered"] as const) {
      expect(box(state, DOCS, { rater })).not.toContain("Nothing leaves");
    }
    expect(box("idle")).not.toContain("cloudflare");
  });

  it("names both places when the user's own model gets the question too", () => {
    const says = textOf(box("answered", OWN, { rater }));
    expect(says).toContain("Your question goes to llm.example:8443, where my-model turns it into a vector");
    expect(says).toContain("Your question and the found chunks go to api.cloudflare.com, which rates them.");
  });
});

describe("AskBox on a dataset that takes no questions", () => {
  it("stays on screen, but the field and the Search button are off", () => {
    const html = box("idle", OTHER_MODEL);
    expect(textOf(html)).toContain("Search docs");
    expect(html).toMatch(/<input[^>]* disabled/);
    expect(html).toMatch(/<button type="submit"[^>]* disabled/);
    expect(html).not.toContain("Type a question");
    expect(box("idle")).toContain("Type a question");
  });

  it("tells a missing model from a missing text", () => {
    expect(textOf(box("idle", OTHER_MODEL))).toContain("First set the model that made its vectors");
    expect(textOf(box("idle", NO_TEXT))).toContain("holds no text");
    expect(textOf(box("idle", NO_TEXT))).toContain("pick a dot on the map, or click any spot in Compare");
    expect(textOf(box("idle", NO_TEXT))).not.toContain("model");
  });
});
