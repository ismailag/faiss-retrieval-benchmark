import { describe, expect, it } from "vitest";
import type { QdrantCollection } from "../api";
import { diskSize, distanceNote, nameProblem, qdrantImport, s3VectorsImport, suggestName } from "./connecting";

describe("suggestName", () => {
  it("makes a valid name from any collection name", () => {
    for (const source of ["Docs_2024 (final)", "ÄÖ", "---", "x".repeat(200), "a.b/c", `${"y".repeat(59)}--z`]) {
      expect(nameProblem(suggestName(source, []), [])).toBeUndefined();
    }
    expect(suggestName("Docs_2024 (final)", [])).toBe("docs-2024-final");
  });

  it("does not take the name of another dataset", () => {
    expect(suggestName("docs", ["docs", "docs-2"])).toBe("docs-3");
    const long = "x".repeat(200);
    const first = suggestName(long, []);
    expect(nameProblem(suggestName(long, [first]), [first])).toBeUndefined();
  });
});

describe("nameProblem", () => {
  it("refuses what the server refuses, and a taken name", () => {
    for (const name of ["", "Docs", "-docs", "a b", "a_b", "x".repeat(65)]) {
      expect(nameProblem(name, [])).toContain("lowercase letters");
    }
    expect(nameProblem("docs", ["docs"])).toContain("You have a dataset with this name");
    expect(nameProblem("docs", ["notes"])).toBeUndefined();
  });
});

describe("what the copy needs", () => {
  it("counts 4 bytes for each number", () => {
    expect(diskSize(1_000_000, 1_024)).toBe("4.1 GB");
    expect(diskSize(10_000, 1_024)).toBe("41 MB");
    expect(diskSize(10, 4)).toBe("less than 1 MB");
  });

  it("warns when the database uses another distance", () => {
    expect(distanceNote("Dot")).toContain("compares these vectors with Dot");
    expect(distanceNote("Cosine")).toBeUndefined();
    expect(distanceNote("cosine")).toBeUndefined();
  });
});

describe("the import a form starts", () => {
  const collection: QdrantCollection = { name: "Docs", n_points: 10, vectors: [], text_fields: ["body"] };

  it("takes the server and its key from the form, and leaves out what was not given", () => {
    const server = { url: "http://localhost:6333", api_key: "k" };
    expect(qdrantImport(server, collection, { vector: "dense", textField: "body", name: "docs" })).toEqual({
      kind: "import_qdrant",
      name: "docs",
      url: "http://localhost:6333",
      api_key: "k",
      collection: "Docs",
      vector_name: "dense",
      text_field: "body",
    });
    const plain = qdrantImport({ url: "http://q" }, collection, { vector: "", textField: "", name: "docs" });
    expect(JSON.parse(JSON.stringify(plain))).toEqual({
      kind: "import_qdrant",
      name: "docs",
      url: "http://q",
      collection: "Docs",
    });
  });

  it("names the bucket, the index and the AWS profile of S3 Vectors", () => {
    const index = { name: "docs", dim: 4, distance: "cosine", text_keys: ["text"] };
    const source = { region: "eu-central-1", profile: "dev", bucket: "b" };
    expect(s3VectorsImport(source, index, { textKey: "text", name: "mine" })).toEqual({
      kind: "import_s3vectors",
      name: "mine",
      bucket: "b",
      index: "docs",
      region: "eu-central-1",
      profile: "dev",
      text_key: "text",
    });
  });
});
