import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModeSwitch } from "../Playground";
import { Headline, NoProjection, ProjectionMode, START_SETTINGS } from "./ProjectionMode";
import { ScaleLegend } from "./ScaleLegend";
import type { Scores } from "./scores";

/** Four vectors that keep 0, 1, 1 and 2 of their 2 nearest neighbors. */
const SCORES: Scores = {
  n: 4,
  kMax: 2,
  kept: new Uint8Array([0, 0, 0, 1, 1, 1, 1, 2]),
  nearest: new Uint16Array([1, 0, 3, 2]),
  dots: 1,
  meanRecall: [0.5, 0.5],
};
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("mode switch", () => {
  it("offers both modes and marks the one in use", () => {
    const html = renderToStaticMarkup(<ModeSwitch mode="projection" onMode={() => {}} />);
    expect(html).toMatch(/aria-pressed="false">Retrieval</);
    expect(html).toMatch(/aria-pressed="true">Projection</);
  });
});

describe("headline", () => {
  it("gives the mean, the median, the share that keeps none, and the random level", () => {
    const shown = text(renderToStaticMarkup(<Headline scores={SCORES} k={2} />));
    expect(shown).toContain("50.0% neighborhood recall@2 · mean of 4 vectors");
    expect(shown).toContain("Median vector 50%");
    expect(shown).toContain("Keep none 25%");
    expect(shown).toContain("Random map 66.7%");
  });
});

describe("without a projection", () => {
  it("offers the stored datasets", () => {
    const datasets = [{ name: "glove", dim: 100, n_base: 9_000, n_queries: 10, n_vectors: 9_000, n_searched: 9_000, public: false, source_hnsw: null, has_text: false, question_model: null }];
    const html = renderToStaticMarkup(<NoProjection datasets={datasets} onSource={() => {}} />);
    expect(text(html)).toContain("glove · 100-D");
    expect(html).not.toContain("data import");
  });

  it("gives the import command when there is none", () => {
    const html = renderToStaticMarkup(<NoProjection datasets={[]} onSource={() => {}} />);
    expect(html).toContain("uv run vecbench data import");
  });
});

describe("color scale", () => {
  const legend = (smoothed: boolean) =>
    renderToStaticMarkup(
      <ScaleLegend
        k={10}
        distribution={{ bars: [{ from: 0, to: 0.5, vectors: 3, height: 3 }], median: 0, none: 0 }}
        mean={0.261}
        smoothDots={15}
        smoothed={smoothed}
        onSmooth={() => {}}
      />,
    );

  it("runs from 0 to 100% and marks the mean", () => {
    const html = legend(false);
    expect(text(html)).toContain("0% 25% 50% 75% 100%");
    expect(html).toContain("left:26.1%");
    expect(html).toContain("linear-gradient(90deg");
  });

  it("says when the colors are smoothed, and that the numbers are not", () => {
    expect(legend(true)).toContain("All numbers and bars stay raw");
    expect(legend(false)).not.toContain("stay raw");
  });
});

describe("projection mode before its first map", () => {
  it("shows one view's skeleton with what is loading", () => {
    const html = renderToStaticMarkup(
      <ProjectionMode
        dataset="glove"
        view={{ dim: 2, seed: 7, n_points: 3_000 }}
        map={undefined}
        mapKey=""
        redrawing={false}
        loading="Drawing the t-SNE map of glove"
        settings={START_SETTINGS}
        onSettings={() => {}}
        camera={{ current: null }}
      />,
    );
    expect(html).toContain("Drawing the t-SNE map of glove");
    expect(html.match(/skeleton-view/g)).toHaveLength(1);
  });
});
