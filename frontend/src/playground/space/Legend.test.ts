import { describe, expect, it } from "vitest";
import { mapNote } from "./Legend";

describe("t-SNE map note", () => {
  it("names the map and says how far nearness on it can be trusted", () => {
    const note = mapNote({ datasetDim: 100, neighborsKept: 0.102 });
    expect(note).toContain("This is a t-SNE map of the normalized 100-D vectors");
    expect(note).toContain("10% of a vector's 10 nearest neighbors are also among its 10 nearest dots");
    expect(note).toContain("all 100 dimensions with cosine similarity");
    expect(note).toContain("The query is the spot you pick on the map.");
    expect(note).toContain(
      "Its 100-D vector is the average of the vectors of the 5 dots nearest to it, nearer dots counting more",
    );
    expect(note).toContain("about 23–28% of a real query's 10 nearest neighbors");
    expect(note).toContain("The search from it is exact.");
    expect(note).not.toContain("Rings");
  });
});
