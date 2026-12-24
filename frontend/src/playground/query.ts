import type { SearchRequest, StoredDataset } from "../api";
import { type Params, searchedVectors } from "./params";

/** The approximate index part of a search request: HNSW or IVF, never both. */
export function approxRequest(params: Params): Pick<SearchRequest, "hnsw" | "ivf"> {
  return params.approx === "ivf"
    ? { ivf: { nlist: params.nlist, nprobe: params.nprobe } }
    : { hnsw: { m: params.m, ef_construction: params.ef_construction, ef_search: params.ef_search } };
}

/** The approximate index's FAISS class and its parameters, for the vector space's title. */
export function approxLabel(params: Params): { index: string; detail: string } {
  return params.approx === "ivf"
    ? { index: "IndexIVFFlat", detail: `nlist ${params.nlist} · nprobe ${params.nprobe}` }
    : {
        index: "IndexHNSWFlat",
        detail: `M ${params.m} · efConstruction ${params.ef_construction} · efSearch ${params.ef_search}`,
      };
}

/** How the approximate index searches, in one sentence for the legend. */
export function method(params: Params): string {
  return params.approx === "hnsw"
    ? `HNSW walks a proximity graph from an entry point and keeps the efSearch best candidates, so it can stop before it reaches a true neighbor.`
    : `IVF compares the query only with the points in the ${params.nprobe === 1 ? "cell whose center is" : `${params.nprobe} cells whose centers are`} nearest to it (brighter points, filled squares).`;
}

/** What the vector space's skeleton says while the first points of a dataset load. */
export function loadingMessage(stored: string | undefined): string {
  return stored
    ? `Drawing the t-SNE map of ${stored}: about 10 to 40 s for 3,000 vectors, up to about 2 minutes for 10,000 vectors in 3-D.`
    : "Loading the points…";
}

/** What the map says while a search on a stored dataset takes long, with the usual causes. */
export function searchingMessage(stored: StoredDataset, question: boolean): string {
  // Only BGE-M3 is loaded by the server; the user's own model runs elsewhere.
  const loads = question && stored.question_model?.host === null;
  const model = loads ? "The first question loads the model, up to about 40 s. " : "";
  return `Searching ${searchedVectors(stored)}. ${model}A new index over many vectors can take minutes.`;
}

/** A spot the user picked on one stored dataset's map; `map` names the map (its points key). */
export interface MapSpot {
  map: string;
  spot: number[];
}

/**
 * The query on a stored dataset's map: the spot last picked on this map, else its first dot.
 * The server builds the query's full vector from the dots around the spot.
 */
export function mapQuery(picked: MapSpot | null, map: string, dots: readonly (readonly number[])[]): number[] {
  return picked?.map === map ? picked.spot : [...(dots[0] ?? [])];
}

/** What a stored dataset is searched from: a spot on one map, or a question, which fits every map. */
export type Start = MapSpot | { question: string };

/** The part of a stored search request that says where to search from: a question or a spot. */
export function searchFrom(
  start: Start | null,
  map: string,
  dots: readonly (readonly number[])[],
): { question: string } | { query: number[] } {
  return start && "question" in start ? start : { query: mapQuery(start, map, dots) };
}

/**
 * Where the query is drawn on a stored dataset's map. The server places a question, so until its
 * answer is here it stays where the last answer on this map was, else on the first dot.
 */
export function queryPoint(
  from: ReturnType<typeof searchFrom>,
  answered: number[] | undefined,
  dots: readonly number[][],
): number[] {
  return "query" in from ? from.query : (answered ?? dots[0] ?? []);
}
