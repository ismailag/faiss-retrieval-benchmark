import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { scene } from "../../theme";
import { textOf } from "../fixtures";
import { Legend, coordinates, gestures, inspecting, type MapInfo, mapNote, mapStats } from "./Legend";

const MAP: MapInfo = {
  datasetDim: 100,
  nPoints: 3000,
  nSearched: 60_000,
  nStored: 60_000,
  qualityQueries: 1000,
  quality: [
    { k: 5, recall: 0.2, trustworthiness: 0.9, continuity: 0.91 },
    { k: 10, recall: 0.102, trustworthiness: 0.9349, continuity: 0.9512 },
  ],
};

const values = (stats: ReturnType<typeof mapStats>) => Object.fromEntries(stats.map((s) => [s.label, s.value]));

describe("t-SNE map note", () => {
  it("names the map and says what the search and the query are", () => {
    const note = mapNote(MAP);
    expect(note).toContain("A t-SNE map of the 100-D vectors");
    expect(note).toContain("all 100 dimensions with cosine similarity");
    expect(note).toContain("the average of the vectors of the 5 dots nearest to it");
    expect(note).toContain("The search from it is exact.");
  });

  it("does not call a typed question a guess", () => {
    const note = mapNote({ ...MAP, asked: true });
    expect(note).toContain("your question's own vector");
    expect(note).not.toContain("a guess");
    expect(note.length).toBeLessThan(400);
  });

  it("keeps the numbers out of the text", () => {
    const note = mapNote(MAP);
    expect(note).not.toContain("60,000");
    expect(note).not.toContain("trustworthiness");
    expect(note.length).toBeLessThan(400);
  });
});

describe("t-SNE map numbers", () => {
  it("shows the coverage, the neighbors kept, trustworthiness and continuity at k 10", () => {
    expect(values(mapStats(MAP))).toEqual({
      Searched: "all 60,000",
      Drawn: "3,000 of 60,000 (5.0%)",
      "Neighbors kept@10": "10%",
      "Trustworthiness@10": "0.93",
      "Continuity@10": "0.95",
    });
  });

  it("explains each number in its hint", () => {
    const hints = Object.fromEntries(mapStats(MAP).map((s) => [s.label, s.hint]));
    expect(hints["Neighbors kept@10"]).toBe(
      "Over 1,000 sampled vectors: the share of a vector's 10 nearest neighbors in 100-D that are also among its 10 nearest dots.",
    );
    expect(hints["Trustworthiness@10"]).toContain("1 means no dot near on the map is far in 100-D");
    expect(hints["Continuity@10"]).toContain("1 means no true neighbor is drawn far away");
    expect(hints.Searched).toContain("also those without a dot");
    expect(hints.Drawn).toContain("about where the map would put it");
  });

  it("says when the map draws the whole dataset", () => {
    const stats = values(mapStats({ ...MAP, nPoints: 4800, nSearched: 4800, nStored: 4800 }));
    expect([stats.Searched, stats.Drawn]).toEqual(["all 4,800", "all 4,800"]);
  });

  it("says when some vectors can never be found", () => {
    const [searched] = mapStats({ ...MAP, nSearched: 100_000, nStored: 1_183_514 });
    expect(searched?.value).toBe("100,000 of 1,183,514 (8.4%)");
    expect(searched?.hint).toContain("The other 1,083,514 vectors are never found.");
  });

  it("adds the clicked query's own neighbors near the spot", () => {
    expect(values(mapStats(MAP, { k: 10, mapRecall: 0.3 }))["This query"]).toBe("3 of 10 near the spot");
    expect(values(mapStats(MAP))).not.toHaveProperty("This query");
  });

  it("leaves the k-10 numbers out when the sample is too small for them", () => {
    expect(Object.keys(values(mapStats({ ...MAP, quality: MAP.quality.slice(0, 1) })))).toEqual([
      "Searched",
      "Drawn",
    ]);
  });
});

describe("the line next to the title of the map", () => {
  it("says at once that a map is a projection, and how much it keeps", () => {
    expect(coordinates(2, MAP)).toMatch(/^t-SNE map · keeps \d+% of the 10 nearest neighbors$/);
    expect(coordinates(2, { ...MAP, quality: [] })).toBe("t-SNE map");
  });

  it("does not call made-up points a map", () => {
    expect(coordinates(3)).toBe("3-D points, Euclidean distance");
  });
});

describe("gestures", () => {
  it("names the way to search in each dimension", () => {
    expect(gestures(2, true)).toContain("click anywhere to search");
    expect(gestures(3, true)).toContain("click a dot to search from its spot");
    expect(gestures(3, false)).toContain("click a point to search from it");
  });
});

describe("how to use the projection", () => {
  it("says that a click inspects a dot, and where a click searches", () => {
    for (const dim of [2, 3] as const) {
      expect(inspecting(dim)).toContain("click a dot to inspect it");
      expect(inspecting(dim)).toContain("Compare");
    }
    expect(inspecting(3)).toContain("Drag to rotate");
  });
});

describe("the legend", () => {
  const html = (scale?: ReactNode, shapesOnly?: boolean) =>
    renderToStaticMarkup(
      <Legend
        dim={3}
        result={undefined}
        approx="ivf"
        hidden={new Set()}
        onToggle={() => {}}
        onMap
        scale={scale}
        shapesOnly={shapesOnly}
      />,
    );
  const legend = (scale?: ReactNode) => textOf(html(scale));

  it("names the marks of the comparison, with the cells of an IVF search", () => {
    for (const word of ["Query", "Vector", "In a scanned cell", "Found", "Missed", "Approximate only", "Cell center"]) {
      expect(legend()).toContain(word);
    }
  });

  it("names only what the projection draws, also when its colors are not known", () => {
    for (const shown of [legend("COLORS"), legend(false)]) {
      for (const word of ["Query", "Found", "Missed", "Approximate only"]) expect(shown).toContain(word);
      expect(shown).not.toMatch(/Vector|cell/i);
    }
    expect(legend("COLORS")).toContain("COLORS");
  });

  it("shows only the shapes of the results while their colors say something else", () => {
    const classes = [scene.correct, scene.missed, scene.approxOnly];
    for (const color of classes) {
      expect(html("COLORS")).toContain(color);
      expect(html("COLORS", true)).not.toContain(color);
    }
    // The same row, so the map under it keeps its place.
    const gray = (shown: string) => classes.reduce((row, color) => row.replaceAll(color, scene.ink2), shown);
    expect(html("COLORS", true)).toBe(gray(html("COLORS")));
  });
});
