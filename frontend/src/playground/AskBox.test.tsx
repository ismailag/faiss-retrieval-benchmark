import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AskBox, type AskState } from "./AskBox";

const box = (asked: string | null, state: AskState) =>
  renderToStaticMarkup(<AskBox asked={asked} state={state} onAsk={() => {}} />);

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

  it("says why the first question is slow", () => {
    expect(box("Who?", "searching")).toContain("loads the model");
  });
});
