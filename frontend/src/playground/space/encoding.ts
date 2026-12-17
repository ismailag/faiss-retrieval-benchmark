import type { PointsResponse, SearchResponse } from "../../api";
import { palette } from "../../theme";

/**
 * The one map from a search result to what the vector space draws: which ids get a mark, in
 * which color and shape, where the lines and the sphere go, and what a hover says. Positions
 * are copied from the API, never computed; classes come only from the API's id lists. 2-D
 * points get z = 0.
 */

export type Vec3 = readonly [number, number, number];
export type Mode = "exact" | "approx";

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
  correct: { color: palette.correct, shape: "disc" },
  missed: { color: palette.missed, shape: "ring" },
  approxOnly: { color: palette.approxOnly, shape: "diamond" },
  cell: { color: palette.centroid, shape: "squareOutline" },
  cellScanned: { color: palette.centroid, shape: "square" },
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

export function encode(
  mode: Mode,
  points: PointsResponse,
  result: SearchResponse,
  hidden: ReadonlySet<Toggle>,
): Encoding {
  const marks: Mark[] = [];
  const shown = (category: Category) => !hidden.has(TOGGLE[category]);
  const categoryOf = new Map<number, Category>();
  const add = (id: number, category: Category, position: Vec3) => {
    if (!shown(category)) return;
    marks.push({ key: `${category}:${id}`, id, category, position, ...STYLE[category] });
  };
  const addPoints = (ids: number[], category: Category) => {
    for (const id of ids) {
      categoryOf.set(id, category);
      add(id, category, vec3(points.points[id]));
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
    .map((id) => ({ key: `link:${id}`, id, from: center, to: vec3(points.points[id]) }));

  const radius = result.exact.distances[result.exact.distances.length - 1] ?? 0;
  return {
    marks,
    links,
    sphere: hidden.has("sphere") ? null : { center, radius },
    scanned,
  };
}

/** Hover text for a point: FAISS rank and distance for listed ids, else a labeled browser value. */
export function describePoint(
  mode: Mode,
  points: PointsResponse,
  result: SearchResponse | undefined,
  id: number,
): string[] {
  const lines = [`id ${id}`];
  if (!result) return lines;
  const exactRank = result.exact.ids.indexOf(id);
  const approxRank = result.approx.ids.indexOf(id);
  const at = (list: { distances: number[] }, rank: number) =>
    (list.distances[rank] ?? Number.NaN).toFixed(4);
  const name = INDEX_NAME[result.approx_index];

  if (mode === "exact" && exactRank >= 0) {
    return [
      ...lines,
      `rank ${exactRank + 1} of ${result.k} · distance ${at(result.exact, exactRank)}`,
      "true neighbor",
    ];
  }
  if (mode === "approx" && approxRank >= 0) {
    return [
      ...lines,
      `${name} rank ${approxRank + 1} of ${result.k} · distance ${at(result.approx, approxRank)}`,
      exactRank >= 0 ? `correct · true rank ${exactRank + 1}` : "approx-only: not a true neighbor",
    ];
  }
  if (mode === "approx" && exactRank >= 0) {
    return [
      ...lines,
      `true rank ${exactRank + 1} · distance ${at(result.exact, exactRank)}`,
      "missed: true neighbor not returned",
    ];
  }
  const p = vec3(points.points[id]);
  const q = vec3(result.query);
  const distance = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  return [...lines, `distance ${distance.toFixed(4)} (computed in the browser)`, `not in the top-${result.k}`];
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
