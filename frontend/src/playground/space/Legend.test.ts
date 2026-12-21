import { describe, expect, it } from "vitest";
import { type MapInfo, mapNote } from "./Legend";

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

describe("t-SNE map note", () => {
  it("names the map and says how far nearness on it can be trusted", () => {
    const note = mapNote(MAP);
    expect(note).toContain("This is a t-SNE map of the normalized 100-D vectors");
    expect(note).toContain(
      "Over 1,000 of them, 10% of a vector's 10 nearest neighbors are also among its 10 nearest dots",
    );
    expect(note).toContain("trustworthiness@10 is 0.93 and continuity@10 0.95");
    expect(note).toContain("all 100 dimensions with cosine similarity");
    expect(note).toContain("The query is the spot you pick on the map.");
    expect(note).toContain(
      "Its 100-D vector is the average of the vectors of the 5 dots nearest to it, nearer dots counting more",
    );
    expect(note).toContain("about 23–28% of a real query's 10 nearest neighbors");
    expect(note).toContain("The search from it is exact.");
    expect(note).not.toContain("Rings");
  });

  it("says how much of the dataset the map draws", () => {
    expect(mapNote(MAP)).toContain(
      "It draws 3,000 of the dataset's 1,183,514 vectors (0.25%); the search runs on these 3,000 only.",
    );
    expect(mapNote({ ...MAP, nPoints: 4800, datasetNBase: 4800 })).toContain(
      "It draws all 4,800 vectors of the dataset.",
    );
  });

  it("reports the clicked query's own neighbors near the spot", () => {
    expect(mapNote(MAP, { k: 10, mapRecall: 0.3 })).toContain(
      "For this query, 3 of its 10 true neighbors are among the 10 dots nearest the spot.",
    );
    expect(mapNote(MAP)).not.toContain("For this query");
  });

  it("leaves the k-10 numbers out when the sample is too small for them", () => {
    const note = mapNote({ ...MAP, quality: MAP.quality.slice(0, 1) });
    expect(note).not.toContain("recall@10");
    expect(note).toContain("This is a t-SNE map");
  });
});
