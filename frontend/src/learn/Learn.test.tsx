import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { CONFIG, DOCS, NO_JOBS, textOf } from "../playground/fixtures";
import { Learn } from "./Learn";

const GLOVE: StoredDataset = { ...DOCS, name: "glove", public: true, has_text: false, question_model: null };
const publicData = (datasets: StoredDataset[], dataset: string | null = null) =>
  renderToStaticMarkup(
    <Learn route={{ page: "learn", topic: "public", dataset }} datasets={datasets} config={CONFIG} jobs={NO_JOBS} />,
  );

describe("Learn", () => {
  it("links its three topics and marks the one on screen", () => {
    const html = renderToStaticMarkup(
      <Learn route={{ page: "learn", topic: "points" }} datasets={[]} config={CONFIG} jobs={NO_JOBS} />,
    );
    expect(html).toMatch(/href="#\/learn\/points" aria-current="page"/);
    expect(html).toContain('href="#/learn/public"');
    expect(html).toContain('href="#/learn/benchmarks"');
  });

  it("gives the import command when there is no public dataset", () => {
    expect(publicData([])).toContain("uv run vecbench data import ann-benchmarks --dataset glove-100-angular");
    expect(publicData([GLOVE])).not.toContain("data import");
  });

  it("opens the first public dataset, and the one in the address", () => {
    const both = [GLOVE, { ...GLOVE, name: "sift" }];
    expect(publicData(both)).toContain("<h1>glove</h1>");
    expect(publicData(both, "sift")).toContain("<h1>sift</h1>");
    expect(textOf(publicData([GLOVE]))).toContain("glove holds no text");
  });
});
