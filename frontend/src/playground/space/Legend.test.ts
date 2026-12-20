import { describe, expect, it } from "vitest";
import { mapNote } from "./Legend";

describe("PCA map note", () => {
  it("states the variance the map keeps and where the search runs", () => {
    const note = mapNote(2, { datasetDim: 100, explained: [0.029, 0.0268] });
    expect(note).toContain("2-D PCA projection of the normalized 100-D vectors");
    expect(note).toContain("keep 5.6% of their variance");
    expect(note).toContain("all 100 dimensions with cosine similarity");
    expect(note).toContain(
      "Rings are queries you can pick: the dataset's own query vectors, kept apart from the vectors that are searched.",
    );
  });
});
