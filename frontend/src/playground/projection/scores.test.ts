import { describe, expect, it } from "vitest";
import type { NeighborhoodResponse, PreservationResponse } from "../../api";
import { aurora, auroraGradient } from "../../theme";
import {
  chance,
  decodeScores,
  distribution,
  kStops,
  neighborsAt,
  recallAt,
  smooth,
  stopIndex,
} from "./scores";

const base64 = (values: number[]) => btoa(String.fromCharCode(...values));

/** Four vectors, k up to 3; each dot's one nearest dot is listed (300 needs both bytes). */
const RESPONSE: PreservationResponse = {
  n_points: 4,
  k_max: 3,
  mean_recall: [0.5, 0.5, 0.5],
  kept: base64([0, 0, 0, 1, 1, 2, 1, 2, 3, 0, 1, 1]),
  smoothing_dots: 1,
  nearest_dots: base64([1, 0, 0, 0, 3, 0, 2, 0]),
};

describe("scores", () => {
  const scores = decodeScores(RESPONSE);

  it("reads the counts row by row", () => {
    expect([...recallAt(scores, 1)]).toEqual([0, 1, 1, 0]);
    expect([...recallAt(scores, 2)]).toEqual([0, 0.5, 1, 0.5]);
    expect(recallAt(scores, 3)[1]).toBeCloseTo(2 / 3);
  });

  it("reads dot ids as little-endian 16-bit numbers", () => {
    const wide = decodeScores({ ...RESPONSE, nearest_dots: base64([44, 1, 0, 0, 3, 0, 2, 0]) });
    expect([...wide.nearest]).toEqual([300, 0, 3, 2]);
  });

  it("rejects a response with missing rows", () => {
    expect(() => decodeScores({ ...RESPONSE, kept: base64([0, 0]) })).toThrow("one row per vector");
  });

  it("smooths over a dot and its nearest dots, and leaves the measurements alone", () => {
    const raw = recallAt(scores, 2);
    expect([...smooth(scores, raw)]).toEqual([0.25, 0.25, 0.75, 0.75]);
    expect([...raw]).toEqual([0, 0.5, 1, 0.5]);
  });

  it("gives the recall of a random map", () => {
    expect(chance(3_000, 30)).toBeCloseTo(30 / 2_999);
  });
});

describe("distribution", () => {
  it("has one bar per possible recall at a small k", () => {
    const { bars, median, none } = distribution(decodeScores(RESPONSE), 2);
    expect(bars.map((b) => b.height)).toEqual([1, 2, 1]);
    // The bar of recall 0.5 is centered on 0.5; the outer bars stop at the scale's ends.
    expect(bars.map((b) => [b.from, b.to])).toEqual([[0, 0.25], [0.25, 0.75], [0.75, 1]]);
    expect(median).toBe(0.5);
    expect(none).toBe(0.25);
  });

  it("averages the two middle vectors", () => {
    expect(distribution(decodeScores(RESPONSE), 1).median).toBe(0.5);
    expect(distribution(decodeScores(RESPONSE), 3).median).toBeCloseTo(0.5);
  });

  it("groups the values of a large k and still counts every vector", () => {
    const kMax = 200;
    const n = 7;
    const kept = new Uint8Array(n * kMax);
    for (let i = 0; i < n; i++) kept[i * kMax + kMax - 1] = i * 30;
    const scores = { n, kMax, kept, nearest: new Uint16Array(n), dots: 1, meanRecall: [] };
    const { bars, median } = distribution(scores, kMax);
    expect(bars.length).toBeLessThanOrEqual(26);
    expect(bars.reduce((sum, b) => sum + b.vectors, 0)).toBe(n);
    expect(bars.at(-1)?.to).toBe(1);
    expect(median).toBeCloseTo(90 / 200);
  });
});

describe("the stops of k", () => {
  it("grow from 1 to the limit and include the usual k", () => {
    const stops = kStops(200);
    expect(stops.slice(0, 3)).toEqual([1, 2, 3]);
    expect(stops.at(-1)).toBe(200);
    expect(stops.every((k, i) => i === 0 || k > (stops[i - 1] ?? 0))).toBe(true);
    expect(stops).toEqual(expect.arrayContaining([5, 10, 20, 25, 50, 100]));
    expect(stops.length).toBeLessThan(60);
  });

  it("end on the limit of a small sample, once", () => {
    expect(kStops(49).slice(-2)).toEqual([45, 49]);
    expect(kStops(50).slice(-2)).toEqual([45, 50]);
    expect(kStops(1)).toEqual([1]);
  });

  it("take the nearest stop for a k between them or outside", () => {
    const at = (k: number, kMax: number) => kStops(kMax)[stopIndex(kStops(kMax), k)];
    expect([at(10, 200), at(51, 200), at(500, 49), at(0, 200)]).toEqual([10, 50, 49, 1]);
  });
});

describe("one vector's neighbors", () => {
  const near: NeighborhoodResponse = {
    row: 0,
    k_max: 4,
    passage: null,
    vectors: { ids: [5, 6, 7, 8], other_ranks: [2, 90, 1, 4], similarities: [0.9, 0.8, 0.7, 0.6], excerpts: null },
    dots: { ids: [7, 5, 9, 8], other_ranks: [3, 1, 40, 4], similarities: [0.7, 0.9, 0.1, 0.6], excerpts: null },
  };
  const groups = (k: number) => neighborsAt(near, k).map((n) => `${n.group} ${n.id}`);

  it("follows k", () => {
    expect(groups(1)).toEqual(["displaced 5", "false 7"]);
    expect(groups(2)).toEqual(["preserved 5", "displaced 6", "false 7"]);
    expect(groups(4)).toEqual(["preserved 5", "displaced 6", "preserved 7", "preserved 8", "false 9"]);
  });

  it("gives each neighbor its rank in both spaces", () => {
    const at4 = neighborsAt(near, 4);
    expect(at4[1]).toEqual({ id: 6, group: "displaced", spaceRank: 2, mapRank: 90, similarity: 0.8 });
    expect(at4[4]).toEqual({ id: 9, group: "false", spaceRank: 40, mapRank: 3, similarity: 0.1 });
  });

  it("gives each neighbor the excerpt of its own id", () => {
    const vectors = { ...near.vectors, excerpts: near.vectors.ids.map((id) => `text ${id}`) };
    const dots = { ...near.dots, excerpts: near.dots.ids.map((id) => (id === 9 ? null : `text ${id}`)) };
    const found = neighborsAt({ ...near, vectors, dots }, 4);
    expect(found.map((n) => n.excerpt)).toEqual(found.map((n) => (n.id === 9 ? null : `text ${n.id}`)));
  });

  it("has as many false neighbors as displaced ones", () => {
    for (const k of [1, 2, 3, 4]) {
      const at = neighborsAt(near, k);
      const size = (g: string) => at.filter((n) => n.group === g).length;
      expect(size("false")).toBe(size("displaced"));
      expect(size("preserved") + size("displaced")).toBe(k);
    }
  });
});

describe("the Aurora scale", () => {
  const luminance = (hex: string) => {
    const [r = 0, g = 0, b = 0] = [1, 3, 5].map((i) => {
      const v = Number.parseInt(hex.slice(i, i + 2), 16) / 255;
      return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };

  it("covers 0 to 1 and gets lighter at every stop", () => {
    expect([aurora[0]?.at, aurora.at(-1)?.at]).toEqual([0, 1]);
    for (let i = 1; i < aurora.length; i++) {
      const [a, b] = [aurora[i - 1], aurora[i]];
      if (!a || !b) throw new Error("missing stop");
      expect(b.at).toBeGreaterThan(a.at);
      expect(luminance(b.color)).toBeGreaterThan(luminance(a.color) * 1.25);
    }
  });

  it("has the same stops in the legend's gradient", () => {
    for (const { at, color } of aurora) expect(auroraGradient).toContain(`${color} ${at * 100}%`);
  });
});
