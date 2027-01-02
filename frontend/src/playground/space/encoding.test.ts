import { describe, expect, it } from "vitest";
import type { PointsResponse, SearchResponse } from "../../api";
import { auroraColor, scene } from "../../theme";
import {
  type Toggle,
  describeCell,
  describePoint,
  describeRelevance,
  dotOf,
  encode,
  idOf,
  isStale,
  ordinal,
  placeOf,
} from "./encoding";

// Six 3-D points and one IVF search with k = 3. The FAISS distances are deliberately not the
// geometric ones, so a test can tell which source a value came from.
const POINTS: PointsResponse = {
  points: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [2, 0, 0],
    [5, 5, 5],
  ],
  cluster_ids: [0, 0, 0, 0, 1, 1],
};

const RESULT: SearchResponse = {
  metric: "l2",
  k: 3,
  query: [0.1, 0.2, 0.3],
  approx_index: "ivf",
  exact: { ids: [0, 1, 2], scores: [0.11, 0.22, 0.33] },
  approx: { ids: [0, 1, 4], scores: [0.11, 0.22, 0.44] },
  matched_ids: [0, 1],
  missed_ids: [2],
  incorrect_ids: [4],
  recall: 2 / 3,
  map_recall: null,
  n_searched: 6,
  positions: null,
  empty_slots: 0,
  ivf: {
    centroids: [
      [0.2, 0.2, 0.2],
      [3, 3, 3],
    ],
    cell_of_point: [0, 0, 0, 0, 1, 1],
    searched_cells: [0],
    points_compared: 6,
  },
  embed_ms: null,
  passages: null,
  timing_us: {
    exact: { median: 1, min: 1, max: 1 },
    approx: { median: 1, min: 1, max: 1 },
    repeats: 1,
  },
};

const NONE: ReadonlySet<Toggle> = new Set();

const POINTS_2D: PointsResponse = {
  points: POINTS.points.map((p) => [p[0] ?? 0, p[1] ?? 0]),
  cluster_ids: POINTS.cluster_ids,
};
const RESULT_2D: SearchResponse = {
  ...RESULT,
  query: [0.1, 0.2],
  ivf: RESULT.ivf && { ...RESULT.ivf, centroids: RESULT.ivf.centroids.map((c) => c.slice(0, 2)) },
};

type Encoded = ReturnType<typeof encode>;

const isPointMark = (m: Encoded["marks"][number]) =>
  m.category !== "cell" && m.category !== "cellScanned";

function pointMarks(e: Encoded): Encoded["marks"] {
  return e.marks.filter(isPointMark);
}

describe("encode", () => {
  it("puts every mark exactly on its point or cell center", () => {
    for (const mode of ["exact", "approx"] as const) {
      const e = encode(mode, POINTS, RESULT, NONE);
      expect(e.marks.length).toBeGreaterThan(0);
      for (const mark of e.marks) {
        const source = mark.category.startsWith("cell")
          ? RESULT.ivf?.centroids[mark.id]
          : POINTS.points[mark.id];
        expect(mark.position).toEqual(source);
      }
    }
  });

  it("puts 2-D marks on their points with z = 0", () => {
    const e = encode("approx", POINTS_2D, RESULT_2D, NONE);
    for (const mark of pointMarks(e)) {
      const [x, y] = POINTS_2D.points[mark.id] ?? [];
      expect(mark.position).toEqual([x, y, 0]);
    }
    expect(e.sphere?.center).toEqual([0.1, 0.2, 0]);
  });

  it("draws every true neighbor as a mint disc in the exact view", () => {
    const marks = pointMarks(encode("exact", POINTS, RESULT, NONE));
    expect(marks.map((m) => m.id)).toEqual([0, 1, 2]);
    for (const mark of marks) {
      expect(mark).toMatchObject({ category: "correct", shape: "disc", color: scene.correct });
    }
  });

  it("draws correct as mint discs, missed as coral rings, approx-only as amber diamonds", () => {
    const byId = new Map(pointMarks(encode("approx", POINTS, RESULT, NONE)).map((m) => [m.id, m]));
    for (const id of [0, 1]) {
      expect(byId.get(id)).toMatchObject({ category: "correct", shape: "disc", color: scene.correct });
    }
    expect(byId.get(2)).toMatchObject({ category: "missed", shape: "ring", color: scene.missed });
    expect(byId.get(4)).toMatchObject({
      category: "approxOnly",
      shape: "diamond",
      color: scene.approxOnly,
    });
  });

  it("colors the results by their relevance, and changes nothing else", () => {
    const relevance = new Map<number, number | null>([[0, 0.03], [1, null], [2, 0.97]]);
    const rated = encode("approx", POINTS, RESULT, NONE, relevance);
    const color = new Map(pointMarks(rated).map((m) => [m.id, m.color]));
    expect(color.get(0)).toBe(auroraColor(0.03));
    expect(color.get(2)).toBe(auroraColor(0.97));
    // No text, and no answer yet.
    expect([color.get(1), color.get(4)]).toEqual([scene.unscored, scene.unscored]);

    const plain = encode("approx", POINTS, RESULT, NONE);
    const colorless = (e: Encoded) => ({
      ...e,
      // A cell is no result, so it keeps its color.
      marks: e.marks.map((m) => (isPointMark(m) ? { ...m, color: "" } : m)),
    });
    expect(colorless(rated)).toEqual(colorless(plain));
  });

  it("draws each listed id exactly once and nothing else", () => {
    const marks = pointMarks(encode("approx", POINTS, RESULT, NONE));
    const ids = marks.map((m) => m.id).sort((a, b) => a - b);
    expect(ids).toEqual([0, 1, 2, 4]);
    expect(new Set(marks.map((m) => m.key)).size).toBe(marks.length);
  });

  it("centers the sphere on the searched query with the k-th exact distance as radius", () => {
    for (const mode of ["exact", "approx"] as const) {
      const e = encode(mode, POINTS, RESULT, NONE);
      expect(e.sphere).toEqual({ center: [0.1, 0.2, 0.3], radius: 0.33 });
    }
  });

  it("links the query only to the ids the view's search returned", () => {
    const exact = encode("exact", POINTS, RESULT, NONE);
    expect(exact.links.map((l) => l.id)).toEqual([0, 1, 2]);
    const approx = encode("approx", POINTS, RESULT, NONE);
    expect(approx.links.map((l) => l.id)).toEqual([0, 1, 4]);
    for (const link of approx.links) {
      expect(link.from).toEqual([0.1, 0.2, 0.3]);
      expect(link.to).toEqual(POINTS.points[link.id]);
    }
  });

  it("marks the points of scanned IVF cells and every cell center in the approximate view", () => {
    const approx = encode("approx", POINTS, RESULT, NONE);
    expect([...(approx.scanned ?? [])]).toEqual([1, 1, 1, 1, 0, 0]);
    const cells = approx.marks.filter((m) => m.category.startsWith("cell"));
    expect(cells.map((c) => [c.id, c.category, c.shape])).toEqual([
      [0, "cellScanned", "square"],
      [1, "cell", "squareOutline"],
    ]);
    const exact = encode("exact", POINTS, RESULT, NONE);
    expect(exact.scanned).toBeNull();
    expect(exact.marks.some((m) => m.category.startsWith("cell"))).toBe(false);
  });

  it("leaves out hidden categories, their links and a hidden sphere", () => {
    const hidden: ReadonlySet<Toggle> = new Set(["missed", "approxOnly", "cells", "sphere"]);
    const e = encode("approx", POINTS, RESULT, hidden);
    expect(e.marks.map((m) => m.category)).toEqual(["correct", "correct"]);
    expect(e.links.map((l) => l.id)).toEqual([0, 1]);
    expect(e.sphere).toBeNull();
  });
});

describe("placeOf", () => {
  const marks = encode("approx", POINTS, RESULT, NONE).marks;

  it("finds the mark of a result, found or not", () => {
    expect(placeOf(marks, 4)).toEqual([2, 0, 0]);
    expect(placeOf(marks, 2)).toEqual([0, 1, 0]);
  });

  it("does not take a cell for the result with the same number", () => {
    // Id 1 is a result and also a cell; id 0 of a search without it is only a cell.
    expect(placeOf(marks, 1)).toEqual([1, 0, 0]);
    expect(placeOf(marks.filter((m) => m.key !== "correct:0"), 0)).toBeNull();
  });

  it("is null for what is not drawn: no result, hidden in the legend, or without a place", () => {
    expect(placeOf(marks, 5)).toBeNull();
    expect(placeOf(encode("approx", POINTS, RESULT, new Set<Toggle>(["missed"])).marks, 2)).toBeNull();
    expect(placeOf(encode("approx", { points: [] }, RESULT, NONE).marks, 2)).toBeNull();
  });
});

describe("describePoint", () => {
  it("uses the FAISS rank and distance for listed ids", () => {
    expect(describePoint("exact", POINTS, RESULT, 2)).toEqual([
      "id 2",
      "rank 3 of 3 · distance 0.3300",
      "true neighbor",
    ]);
    expect(describePoint("approx", POINTS, RESULT, 1)).toEqual([
      "id 1",
      "IVF rank 2 of 3 · distance 0.2200",
      "correct · true rank 2",
    ]);
    expect(describePoint("approx", POINTS, RESULT, 2)).toEqual([
      "id 2",
      "true rank 3 · distance 0.3300",
      "missed: true neighbor not returned",
    ]);
    expect(describePoint("approx", POINTS, RESULT, 4)).toEqual([
      "id 4",
      "IVF rank 3 of 3 · distance 0.4400",
      "approx-only: not a true neighbor",
    ]);
  });

  it("computes and labels the distance of any other point in the browser", () => {
    // Point 5 = (5, 5, 5); query = (0.1, 0.2, 0.3).
    const expected = Math.hypot(4.9, 4.8, 4.7).toFixed(4);
    expect(describePoint("approx", POINTS, RESULT, 5)).toEqual([
      "id 5",
      `distance ${expected} (computed in the browser)`,
      "not in the top-3",
    ]);
  });

  it("names only the id while no result is shown", () => {
    expect(describePoint("exact", POINTS, undefined, 3)).toEqual(["id 3"]);
  });
});

describe("describeRelevance", () => {
  it("gives the number behind the color of a mark, or says that there is none", () => {
    const relevance = new Map<number, number | null>([[7, 0.968], [8, null]]);
    expect(describeRelevance(relevance, 7)).toBe("predicted relevance 0.97");
    expect(describeRelevance(relevance, 8)).toBe("relevance not known");
    expect(describeRelevance(relevance, 9)).toBe("relevance not known");
  });
});

describe("describeCell", () => {
  it("says whether the search scanned the cell and in which order", () => {
    expect(describeCell(RESULT, 0)).toEqual(["cell 0 center", "scanned, 1st nearest to the query"]);
    expect(describeCell(RESULT, 1)).toEqual(["cell 1 center", "not scanned"]);
  });
});

describe("ordinal", () => {
  it("uses th for 11 to 13", () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111].map(ordinal)).toEqual([
      "1st",
      "2nd",
      "3rd",
      "4th",
      "11th",
      "12th",
      "13th",
      "21st",
      "22nd",
      "101st",
      "111th",
    ]);
  });
});

describe("isStale", () => {
  const fresh = { result: RESULT, pending: false, dragging: false, query: [0.1, 0.2, 0.3] };

  it("is fresh only when the result answers the shown query and parameters", () => {
    expect(isStale(fresh)).toBe(false);
  });

  it("is stale without a result, while a newer request runs, during a drag, or for another query", () => {
    expect(isStale({ ...fresh, result: undefined })).toBe(true);
    expect(isStale({ ...fresh, pending: true })).toBe(true);
    expect(isStale({ ...fresh, dragging: true })).toBe(true);
    expect(isStale({ ...fresh, query: [0.1, 0.2, 0.31] })).toBe(true);
    expect(isStale({ ...fresh, query: [0.1, 0.2] })).toBe(true);
  });
});

describe("stored datasets: cosine on a t-SNE map", () => {
  const COSINE: SearchResponse = {
    ...RESULT,
    metric: "cosine",
    exact: { ids: [0, 1, 2], scores: [0.99, 0.95, 0.9] },
    approx: { ids: [0, 1, 4], scores: [0.99, 0.95, 0.8] },
  };
  const MAP = POINTS;

  it("draws no search sphere: map distance is not the search's similarity", () => {
    expect(encode("exact", MAP, COSINE, new Set()).sphere).toBeNull();
  });

  it("draws each result at the place the API gives, also one without a dot", () => {
    // Two dots, for dataset rows 40 and 90; row 7 was found but is not drawn.
    const map = { points: [[1, 2], [3, 4]], rows: [40, 90] };
    const found: SearchResponse = {
      ...COSINE,
      query: [0, 0],
      exact: { ids: [90, 7], scores: [0.9, 0.8] },
      approx: { ids: [90, 40], scores: [0.9, 0.7] },
      matched_ids: [90],
      missed_ids: [7],
      incorrect_ids: [40],
      positions: [
        { row: 7, point: [8, 9] },
        { row: 40, point: [1, 2] },
        { row: 90, point: [3, 4] },
      ],
      ivf: null,
    };
    const e = encode("approx", map, found, new Set());

    expect(e.marks.map((m) => [m.id, m.category, m.position])).toEqual([
      [90, "correct", [3, 4, 0]],
      [7, "missed", [8, 9, 0]],
      [40, "approxOnly", [1, 2, 0]],
    ]);
    expect(e.links.map((l) => l.to)).toEqual([[3, 4, 0], [1, 2, 0]]);
    // A hover over the second dot names its dataset row, so it finds its rank.
    expect(describePoint("exact", map, found, idOf(map, 1))[0]).toBe("id 90");
    expect(describePoint("exact", map, found, idOf(map, 1))[1]).toContain("rank 1 of 3");
  });

  it("names similarities, and gives no browser distance on the map", () => {
    expect(describePoint("exact", MAP, COSINE, 1)).toEqual(["id 1", "rank 2 of 3 · similarity 0.9500", "true neighbor"]);
    expect(describePoint("approx", MAP, COSINE, 5)).toEqual(["id 5", "not in the top-3"]);
  });
});

describe("dotOf", () => {
  it("finds the dot of a result, and says when the map does not draw it", () => {
    const sample = { points: [[0, 0], [1, 1]], rows: [40, 7] };
    expect(dotOf(sample, 7)).toBe(1);
    expect(dotOf(sample, idOf(sample, 0))).toBe(0);
    expect(dotOf(sample, 8)).toBe(-1);
    expect(dotOf(POINTS, 5)).toBe(5);
    expect(dotOf(POINTS, 6)).toBe(-1);
  });
});
