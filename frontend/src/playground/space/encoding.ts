import type { SearchResponse } from "../../api";
import { auroraColor, scene } from "../../theme";
import type { Relevance } from "../relevance";

/**
 * The one map from a search result to what the vector space draws: which ids get a mark, in
 * which color and shape, where the lines and the sphere go, and what a hover says. Positions
 * are copied from the API, never computed; classes come only from the API's id lists. 2-D
 * points get z = 0.
 *
 * On a stored dataset the search is cosine in the vectors' full dimension and the view is a t-SNE
 * map, so map distance says nothing exact about the search: no search sphere, and no distance
 * computed in the browser.
 */

/** What the vector space draws besides a result: synthetic points, or a stored dataset's map. */
export interface SpacePoints {
  points: number[][];
  /** Stored dataset only: the id of each point in a search result, its dataset row. */
  rows?: number[];
}

/** The id that a search result uses for the drawn point at this index. */
export function idOf(points: SpacePoints, index: number): number {
  return points.rows?.[index] ?? index;
}

/** The index of the drawn point with this id, or -1 when the map does not draw it. */
export function dotOf(points: SpacePoints, id: number): number {
  return points.rows ? points.rows.indexOf(id) : id in points.points ? id : -1;
}

export type Vec3 = readonly [number, number, number];
export type Mode = "exact" | "approx";

export const TITLES: Record<Mode, string> = { exact: "Exact search", approx: "Approximate search" };

/** What a mark stands for. Every true neighbor in the exact view counts as "correct". */
export type Category = "correct" | "missed" | "approxOnly" | "cell" | "cellScanned";

/** What the legend can hide. "cells" hides every IVF cell center. */
export type Toggle = "correct" | "missed" | "approxOnly" | "cells" | "sphere";

export type Shape = "disc" | "ring" | "diamond" | "square" | "squareOutline";

export interface Mark {
  /** Stable while the id keeps its category, so a transition can follow it. */
  key: string;
  /** Point id, or cell id for a cell center. */
  id: number;
  category: Category;
  position: Vec3;
  color: string;
  shape: Shape;
}

/** A line from the searched query to one returned id. */
export interface Link {
  key: string;
  id: number;
  from: Vec3;
  to: Vec3;
}

export interface Encoding {
  marks: Mark[];
  links: Link[];
  /** Around the searched query, out to the k-th true neighbor; null when hidden. */
  sphere: { center: Vec3; radius: number } | null;
  /** Per point: 1 if it lies in a cell the IVF search scanned. Approximate view, IVF only. */
  scanned: Uint8Array | null;
}

const STYLE: Record<Category, { color: string; shape: Shape }> = {
  correct: { color: scene.correct, shape: "disc" },
  missed: { color: scene.missed, shape: "ring" },
  approxOnly: { color: scene.approxOnly, shape: "diamond" },
  cell: { color: scene.centroid, shape: "squareOutline" },
  cellScanned: { color: scene.centroid, shape: "square" },
};

const TOGGLE: Record<Category, Toggle> = {
  correct: "correct",
  missed: "missed",
  approxOnly: "approxOnly",
  cell: "cells",
  cellScanned: "cells",
};

const INDEX_NAME = { hnsw: "HNSW", ivf: "IVF" } as const;

/** A point or a query as three coordinates; 2-D gets z = 0. */
export function vec3(p: readonly number[] | undefined): Vec3 {
  return [p?.[0] ?? Number.NaN, p?.[1] ?? Number.NaN, p?.[2] ?? 0];
}

export function ordinal(n: number): string {
  const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${suffix}`;
}

/** The color of a result by its relevance; gray without a number. */
function relevanceColor(relevance: number | null | undefined): string {
  return typeof relevance === "number" ? auroraColor(relevance) : scene.unscored;
}

/** With `relevance`, the color of a result says how relevant it is; its shape still says its class. */
export function encode(
  mode: Mode,
  points: SpacePoints,
  result: SearchResponse,
  hidden: ReadonlySet<Toggle>,
  relevance?: Relevance,
): Encoding {
  const marks: Mark[] = [];
  // A stored dataset is searched whole and drawn in part, so the API says where each result lies.
  const places = result.positions && new Map(result.positions.map((p) => [p.row, p.point]));
  const at = (id: number) => vec3(places ? places.get(id) : points.points[id]);
  const shown = (category: Category) => !hidden.has(TOGGLE[category]);
  const categoryOf = new Map<number, Category>();
  const add = (id: number, category: Category, position: Vec3, color = STYLE[category].color) => {
    if (!shown(category)) return;
    marks.push({ key: `${category}:${id}`, id, category, position, color, shape: STYLE[category].shape });
  };
  const addPoints = (ids: number[], category: Category) => {
    for (const id of ids) {
      categoryOf.set(id, category);
      add(id, category, at(id), relevance && relevanceColor(relevance.get(id)));
    }
  };

  if (mode === "exact") {
    addPoints(result.exact.ids, "correct");
  } else {
    addPoints(result.matched_ids, "correct");
    addPoints(result.missed_ids, "missed");
    addPoints(result.incorrect_ids, "approxOnly");
  }

  const cells = mode === "approx" ? result.ivf : null;
  let scanned: Uint8Array | null = null;
  if (cells) {
    const searched = new Set(cells.searched_cells);
    scanned = Uint8Array.from(cells.cell_of_point, (cell) => (searched.has(cell) ? 1 : 0));
    cells.centroids.forEach((center, cell) =>
      add(cell, searched.has(cell) ? "cellScanned" : "cell", vec3(center)),
    );
  }

  const center = vec3(result.query);
  const returned = mode === "exact" ? result.exact.ids : result.approx.ids;
  const links: Link[] = returned
    .filter((id) => shown(categoryOf.get(id) ?? "correct"))
    .map((id) => ({ key: `link:${id}`, id, from: center, to: at(id) }));

  const radius = result.exact.scores[result.exact.scores.length - 1] ?? 0;
  return {
    marks,
    links,
    sphere: hidden.has("sphere") || result.metric === "cosine" ? null : { center, radius },
    scanned,
  };
}

/** A mark of a cell center, and not of a result. */
export const isCell = ({ category }: Mark) => category === "cell" || category === "cellScanned";

/** Where the result with this id is drawn; null when it is not, so also when the legend hides it. */
export function placeOf(marks: readonly Mark[], id: number): Vec3 | null {
  const place = marks.find((m) => m.id === id && !isCell(m))?.position;
  return place?.every(Number.isFinite) ? place : null;
}

/**
 * Hover text for the vector with this result id: FAISS rank and score for listed ids, else (L2
 * only) a labeled browser value.
 */
export function describePoint(
  mode: Mode,
  points: SpacePoints,
  result: SearchResponse | undefined,
  id: number,
): string[] {
  const lines = [`id ${id}`];
  if (!result) return lines;
  const exactRank = result.exact.ids.indexOf(id);
  const approxRank = result.approx.ids.indexOf(id);
  const at = (list: { scores: number[] }, rank: number) =>
    (list.scores[rank] ?? Number.NaN).toFixed(4);
  const name = INDEX_NAME[result.approx_index];
  const score = result.metric === "cosine" ? "similarity" : "distance";

  if (mode === "exact" && exactRank >= 0) {
    return [
      ...lines,
      `rank ${exactRank + 1} of ${result.k} · ${score} ${at(result.exact, exactRank)}`,
      "true neighbor",
    ];
  }
  if (mode === "approx" && approxRank >= 0) {
    return [
      ...lines,
      `${name} rank ${approxRank + 1} of ${result.k} · ${score} ${at(result.approx, approxRank)}`,
      exactRank >= 0 ? `correct · true rank ${exactRank + 1}` : "approx-only: not a true neighbor",
    ];
  }
  if (mode === "approx" && exactRank >= 0) {
    return [
      ...lines,
      `true rank ${exactRank + 1} · ${score} ${at(result.exact, exactRank)}`,
      "missed: true neighbor not returned",
    ];
  }
  if (result.metric === "cosine") return [...lines, `not in the top-${result.k}`];
  const p = vec3(points.points[id]);
  const q = vec3(result.query);
  const distance = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  return [...lines, `distance ${distance.toFixed(4)} (computed in the browser)`, `not in the top-${result.k}`];
}

/** Hover text for the color of a result that `encode` drew with `relevance`. */
export function describeRelevance(relevance: Relevance, id: number): string {
  const value = relevance.get(id);
  return typeof value === "number" ? `predicted relevance ${value.toFixed(2)}` : "relevance not known";
}

export function describeCell(result: SearchResponse, cell: number): string[] {
  const order = result.ivf ? result.ivf.searched_cells.indexOf(cell) + 1 : 0;
  return [
    `cell ${cell} center`,
    order > 0 ? `scanned, ${ordinal(order)} nearest to the query` : "not scanned",
  ];
}

/**
 * True while the drawn result does not answer what the screen shows: no result yet, a newer
 * request (other parameters) still running, the query being dragged, or another query.
 */
export function isStale(state: {
  result: SearchResponse | undefined;
  pending: boolean;
  dragging: boolean;
  query: readonly number[];
}): boolean {
  const { result, pending, dragging, query } = state;
  if (!result || pending || dragging || result.query.length !== query.length) return true;
  return result.query.some((v, i) => Math.abs(v - (query[i] ?? Number.NaN)) > 1e-9 * Math.max(1, Math.abs(v)));
}
