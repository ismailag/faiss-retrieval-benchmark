import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DOCS, textOf } from "../playground/fixtures";
import { DataList, readiness } from "./DataList";

describe("readiness", () => {
  it("says where a question goes", () => {
    expect(readiness(DOCS)).toContain("stay on this computer");
    const own = { ...DOCS, question_model: { name: "mine", host: "llm.example" } };
    expect(readiness(own)).toContain("go to llm.example");
    expect(readiness(own)).not.toContain("this computer");
  });

  it("tells a missing model from a missing text", () => {
    expect(readiness({ ...DOCS, question_model: null })).toContain("set its question model");
    expect(readiness({ ...DOCS, has_text: false, question_model: null })).toContain("no text");
  });
});

describe("DataList", () => {
  it("links each dataset to its page", () => {
    const html = renderToStaticMarkup(<DataList datasets={[DOCS, { ...DOCS, name: "notes" }]} onRemoved={() => {}} />);
    expect(html).toContain('href="#/data/docs"');
    expect(html).toContain('href="#/data/notes"');
    expect(textOf(html)).toContain("4,800 vectors · 1,024 dimensions");
  });

  it("asks before it removes a dataset", () => {
    const html = renderToStaticMarkup(<DataList datasets={[DOCS]} onRemoved={() => {}} />);
    expect(html).toContain('aria-label="Remove docs"');
    expect(html).not.toContain("Delete the copy");
  });

  it("says what to do when there is no data", () => {
    expect(textOf(renderToStaticMarkup(<DataList datasets={[]} onRemoved={() => {}} />))).toContain("No data yet");
    expect(renderToStaticMarkup(<DataList datasets={[]} onRemoved={() => {}} />)).toContain('href="#/connect"');
  });
});
