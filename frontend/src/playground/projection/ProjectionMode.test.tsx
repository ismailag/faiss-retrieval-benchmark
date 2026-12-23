import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Headline, ProjectionMode, START_SETTINGS } from "./ProjectionMode";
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

describe("headline", () => {
  it("gives the mean, the median, the share that keeps none, and the random level", () => {
    const shown = text(renderToStaticMarkup(<Headline scores={SCORES} k={2} />));
    expect(shown).toContain("50.0% neighborhood recall@2 · mean of 4 vectors");
    expect(shown).toContain("Median vector 50%");
    expect(shown).toContain("Keep none 25%");
    expect(shown).toContain("Random map 66.7%");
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

describe("map quality before its first map", () => {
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
