import { describe, expect, it } from "vitest";
import { mapNote } from "./Legend";

describe("UMAP map note", () => {
  it("names the map and says how far nearness on it can be trusted", () => {
    const note = mapNote({ datasetDim: 100, neighborsKept: 0.102 });
    expect(note).toContain("UMAP map of the normalized 100-D vectors");
    expect(note).toContain("10% of a vector's 10 nearest neighbors are also among its 10 nearest dots");
    expect(note).toContain("all 100 dimensions with cosine similarity");
    expect(note).toContain(
      "Rings are queries you can pick: the dataset's own query vectors, kept apart from the vectors that are searched.",
    );
  });
});
