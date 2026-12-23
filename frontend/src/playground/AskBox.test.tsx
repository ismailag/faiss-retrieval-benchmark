import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { AskBox, type AskState } from "./AskBox";

const DOCS: StoredDataset = { name: "docs-bge", dim: 1_024, n_base: 900, n_queries: 100, n_vectors: 1_000, n_searched: 1_000, public: false, source_hnsw: null, has_text: true, question_model: { name: "bge-m3-int8", host: null } };
const OTHER_MODEL: StoredDataset = { ...DOCS, name: "docs", dim: 384, question_model: null };
const NO_TEXT: StoredDataset = { ...DOCS, name: "glove", dim: 100, public: false, source_hnsw: null, has_text: false, question_model: null };
const COMMON = { dataset: DOCS, askable: ["docs-bge"], onAsk: () => {}, onSwitch: () => {} };

const box = (asked: string | null, state: AskState) =>
  renderToStaticMarkup(<AskBox {...COMMON} asked={asked} state={state} />);
const blocked = (dataset: StoredDataset, askable: string[] = ["docs-bge"]) =>
  renderToStaticMarkup(<AskBox {...COMMON} dataset={dataset} askable={askable} asked={null} state="idle" />);
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("AskBox", () => {
  it("cannot send an empty question", () => {
    expect(box(null, "idle")).toMatch(/<button[^>]* disabled/);
    expect(box("Who?", "answered")).not.toMatch(/<button[^>]* disabled/);
  });

  it("shows the question again after a mode switch", () => {
    expect(box("Who?", "answered")).toContain('value="Who?"');
  });

  it("says that the point on the map is approximate and the search is not", () => {
    const html = box("Who?", "answered");
    expect(html).toContain("about where your question lies");
    expect(html).toContain("not its place on the map");
    expect(box(null, "idle")).not.toContain("about where your question lies");
  });

  it("gives the outcome of an answered question, with a link to the texts", () => {
    const answered = renderToStaticMarkup(
      <AskBox {...COMMON} asked="Who?" state="answered" outcome="HNSW lost 1 of 3 texts." />,
    );
    expect(answered).toContain('HNSW lost 1 of 3 texts. <a href="#texts">Read the texts</a>');
    const searching = renderToStaticMarkup(
      <AskBox {...COMMON} asked="Who?" state="searching" outcome="HNSW lost 1 of 3 texts." />,
    );
    expect(searching).not.toContain("HNSW lost");
  });

  it("warns above the outcome when no text is close to the question", () => {
    const html = renderToStaticMarkup(
      <AskBox {...COMMON} asked="Who?" state="answered" warning="No text is close." outcome="HNSW lost 1." />,
    );
    expect(html.indexOf("No text is close.")).toBeGreaterThan(-1);
    expect(html.indexOf("No text is close.")).toBeLessThan(html.indexOf("HNSW lost 1."));
    expect(box("Who?", "answered")).not.toContain("ask-warning");
  });

  it("says why the first question is slow", () => {
    expect(box("Who?", "searching")).toContain("loads the model");
  });
});

describe("AskBox with the user's own model", () => {
  const OWN: StoredDataset = { ...DOCS, question_model: { name: "my-model", host: "llm.example:8443" } };
  const own = (state: AskState) =>
    text(renderToStaticMarkup(<AskBox {...COMMON} dataset={OWN} asked="Who?" state={state} />));

  it("says where the question goes, before and while it is sent", () => {
    expect(own("idle")).toContain("Your question goes to llm.example:8443, where my-model turns it into a vector");
    expect(own("searching")).toContain("Your question went to llm.example:8443");
  });

  it("never says that nothing leaves this computer", () => {
    for (const state of ["idle", "searching", "answered"] as const) {
      expect(own(state)).not.toContain("Nothing leaves");
      expect(own(state)).not.toContain("BGE-M3");
    }
    expect(text(box(null, "idle"))).toContain("Nothing leaves this computer");
  });
});

describe("AskBox on a dataset that takes no questions", () => {
  it("stays on screen, but the field and the Ask button are off", () => {
    const html = blocked(OTHER_MODEL);
    expect(text(html)).toContain("Ask the map");
    expect(html).toMatch(/<input[^>]* disabled/);
    expect(html).toMatch(/<button type="submit"[^>]* disabled/);
    expect(html).not.toContain("press Enter");
    expect(box(null, "idle")).not.toMatch(/<input[^>]* disabled/);
  });

  it("says that the unknown model is the reason, and how to check it or make new vectors", () => {
    const shown = text(blocked(OTHER_MODEL));
    expect(shown).toContain("not known which model made its vectors");
    expect(shown).toContain("vecbench model check --dataset docs");
    expect(shown).toContain("vecbench data embed --from docs --name docs-bge");
  });

  it("says that missing text is the reason, without a command that would fail", () => {
    const shown = text(blocked(NO_TEXT));
    expect(shown).toContain("holds no text");
    expect(shown).not.toContain("data embed");
  });

  it("offers every dataset that takes questions, and only then", () => {
    const shown = text(blocked(NO_TEXT, ["docs-bge", "notes-bge"]));
    expect(shown).toContain("Switch to docs-bge");
    expect(shown).toContain("Switch to notes-bge");
    expect(text(blocked(NO_TEXT, []))).not.toContain("Switch to");
    expect(text(box(null, "idle"))).not.toContain("Switch to");
  });
});
