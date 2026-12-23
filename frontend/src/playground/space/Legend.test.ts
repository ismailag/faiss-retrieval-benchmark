import { describe, expect, it } from "vitest";
import { type MapInfo, mapNote, mapStats } from "./Legend";

const MAP: MapInfo = {
  datasetDim: 100,
  nPoints: 3000,
  datasetNBase: 1_183_514,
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
    expect(note).not.toContain("1,183,514");
    expect(note).not.toContain("trustworthiness");
    expect(note.length).toBeLessThan(400);
  });
});

describe("t-SNE map numbers", () => {
  it("shows the coverage, the neighbors kept, trustworthiness and continuity at k 10", () => {
    expect(values(mapStats(MAP))).toEqual({
      "Drawn and searched": "3,000 of 1,183,514 (0.25%)",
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
    expect(hints["Drawn and searched"]).toContain("the search runs on these 3,000 only");
  });

  it("says when the map draws the whole dataset", () => {
    expect(values(mapStats({ ...MAP, nPoints: 4800, datasetNBase: 4800 }))["Drawn and searched"]).toBe(
      "all 4,800",
    );
  });

  it("adds the clicked query's own neighbors near the spot", () => {
    expect(values(mapStats(MAP, { k: 10, mapRecall: 0.3 }))["This query"]).toBe("3 of 10 near the spot");
    expect(values(mapStats(MAP))).not.toHaveProperty("This query");
  });

  it("leaves the k-10 numbers out when the sample is too small for them", () => {
    expect(Object.keys(values(mapStats({ ...MAP, quality: MAP.quality.slice(0, 1) })))).toEqual([
      "Drawn and searched",
    ]);
  });
});
