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

  it("gives the outcome of an answered question, with a link to the texts", () => {
    const answered = renderToStaticMarkup(
      <AskBox asked="Who?" state="answered" outcome="HNSW lost 1 of 3 texts." onAsk={() => {}} />,
    );
    expect(answered).toContain('HNSW lost 1 of 3 texts. <a href="#texts">Read the texts</a>');
    const searching = renderToStaticMarkup(
      <AskBox asked="Who?" state="searching" outcome="HNSW lost 1 of 3 texts." onAsk={() => {}} />,
    );
    expect(searching).not.toContain("HNSW lost");
  });

  it("warns above the outcome when no text is close to the question", () => {
    const html = renderToStaticMarkup(
      <AskBox asked="Who?" state="answered" warning="No text is close." outcome="HNSW lost 1." onAsk={() => {}} />,
    );
    expect(html.indexOf("No text is close.")).toBeGreaterThan(-1);
    expect(html.indexOf("No text is close.")).toBeLessThan(html.indexOf("HNSW lost 1."));
    expect(box("Who?", "answered")).not.toContain("ask-warning");
  });

  it("says why the first question is slow", () => {
    expect(box("Who?", "searching")).toContain("loads the model");
  });
});
