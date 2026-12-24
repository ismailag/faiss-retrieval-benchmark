import type { NewJob, QdrantCollection, QdrantSource, S3VectorsIndex, S3VectorsSource } from "../api";

const LONGEST_NAME = 64;

/** A free dataset name made from the name of a collection or an index. */
export function suggestName(source: string, taken: readonly string[]): string {
  const base =
    source
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .slice(0, LONGEST_NAME - 4)
      .replace(/^-+|-+$/g, "") || "my-data";
  let name = base;
  for (let i = 2; taken.includes(name); i++) name = `${base}-${i}`;
  return name;
}

/** Why the user cannot use this dataset name; undefined when they can. */
export function nameProblem(name: string, taken: readonly string[]): string | undefined {
  if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(name)) {
    return "Use 1 to 64 lowercase letters, digits and hyphens. Start with a letter or a digit.";
  }
  return taken.includes(name) ? "You have a dataset with this name." : undefined;
}

/** How much disk the copied vectors take: 4 bytes for each number. */
export function diskSize(vectors: number, dim: number): string {
  const megabytes = (vectors * dim * 4) / 1e6;
  if (megabytes >= 1_000) return `${(megabytes / 1_000).toFixed(1)} GB`;
  return megabytes >= 1 ? `${megabytes.toFixed(0)} MB` : "less than 1 MB";
}

/** What the user should know when their database does not compare vectors by cosine similarity. */
export function distanceNote(distance: string): string | undefined {
  return distance.toLowerCase() === "cosine"
    ? undefined
    : `Your database compares these vectors with ${distance}. This tool uses cosine similarity, so its order of the texts can differ from yours.`;
}

/** An empty field means: not given. */
export const given = (value: string): string | undefined => value.trim() || undefined;

/** The import of a Qdrant collection with the user's choices. */
export function qdrantImport(
  source: QdrantSource,
  collection: QdrantCollection,
  choice: { vector: string; textField: string; name: string },
): NewJob {
  return {
    kind: "import_qdrant",
    name: choice.name,
    url: source.url,
    api_key: source.api_key,
    collection: collection.name,
    vector_name: given(choice.vector),
    text_field: given(choice.textField),
  };
}

/** The import of an S3 Vectors index with the user's choices. */
export function s3VectorsImport(
  source: S3VectorsSource & { bucket: string },
  index: S3VectorsIndex,
  choice: { textKey: string; name: string },
): NewJob {
  return {
    kind: "import_s3vectors",
    name: choice.name,
    bucket: source.bucket,
    index: index.name,
    region: source.region,
    profile: source.profile,
    text_key: given(choice.textKey),
  };
}
