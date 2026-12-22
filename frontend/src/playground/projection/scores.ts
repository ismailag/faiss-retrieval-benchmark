import type { NeighborhoodResponse, PreservationResponse } from "../../api";

/**
 * What the projection view shows, as numbers: each vector's neighborhood recall at any k, the
 * smoothed colors, the distribution, and the neighbors of one vector. The counts and ranks come
 * from the server; nothing here searches.
 */

export interface Scores {
  n: number;
  kMax: number;
  /** n x kMax: at [i * kMax + k - 1], how many of vector i's k nearest neighbors the map keeps. */
  kept: Uint8Array;
  /** n x dots: the dots nearest to each dot on the map, for smoothing. */
  nearest: Uint16Array;
  dots: number;
  /** Mean recall@k over every vector, at [k - 1]. */
  meanRecall: readonly number[];
}

function bytes(base64: string): Uint8Array {
  const text = atob(base64);
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}

export function decodeScores(response: PreservationResponse): Scores {
  const { n_points: n, k_max: kMax, smoothing_dots: dots } = response;
  const kept = bytes(response.kept);
  const ids = bytes(response.nearest_dots);
  if (kept.length !== n * kMax || ids.length !== n * dots * 2) {
    throw new Error("the preservation response does not have one row per vector");
  }
  const nearest = new Uint16Array(n * dots);
  const view = new DataView(ids.buffer);
  for (let i = 0; i < nearest.length; i++) nearest[i] = view.getUint16(i * 2, true);
  return { n, kMax, kept, nearest, dots, meanRecall: response.mean_recall };
}

/** The k the slider stops at and playing visits: every k at first, where recall changes fast. */
export function kStops(kMax: number): number[] {
  const stops: number[] = [];
  for (let k = 1; k < kMax; k += k < 30 ? 1 : k < 100 ? 5 : 10) stops.push(k);
  return [...stops, kMax];
}

/** Index of the stop nearest to k. */
export function stopIndex(stops: readonly number[], k: number): number {
  let best = 0;
  stops.forEach((stop, i) => {
    if (Math.abs(stop - k) < Math.abs((stops[best] ?? 0) - k)) best = i;
  });
  return best;
}

/** Every vector's neighborhood recall@k: the measurement itself. */
export function recallAt(scores: Scores, k: number): Float32Array {
  const out = new Float32Array(scores.n);
  for (let i = 0; i < scores.n; i++) out[i] = (scores.kept[i * scores.kMax + k - 1] ?? 0) / k;
  return out;
}

/** For the colors only: each dot's mean value over itself and the dots nearest to it on the map. */
export function smooth(scores: Scores, values: Float32Array): Float32Array {
  const { n, dots, nearest } = scores;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let sum = values[i] ?? 0;
    for (let j = 0; j < dots; j++) sum += values[nearest[i * dots + j] ?? 0] ?? 0;
    out[i] = sum / (dots + 1);
  }
  return out;
}

/** Recall@k of a map that places the dots at random: it grows with k, so compare with it. */
export function chance(n: number, k: number): number {
  return k / (n - 1);
}

export interface Bar {
  /** Where the bar sits on the 0 to 1 scale: halfway to the possible recalls next to it. */
  from: number;
  to: number;
  vectors: number;
  /** Vectors per possible recall value in the bar, so a bar of fewer values is not shorter. */
  height: number;
}

const MAX_BARS = 26;

export interface Distribution {
  bars: Bar[];
  median: number;
  /** Share of the vectors that keep none of their k nearest neighbors. */
  none: number;
}

/** How the vectors' raw recall@k is distributed. Recall@k has only k + 1 possible values. */
export function distribution(scores: Scores, k: number): Distribution {
  const count = new Array<number>(k + 1).fill(0);
  for (let i = 0; i < scores.n; i++) {
    const kept = scores.kept[i * scores.kMax + k - 1] ?? 0;
    count[kept] = (count[kept] ?? 0) + 1;
  }
  const width = Math.ceil((k + 1) / MAX_BARS);
  const bars: Bar[] = [];
  for (let start = 0; start <= k; start += width) {
    const values = count.slice(start, start + width);
    const vectors = values.reduce((a, b) => a + b, 0);
    bars.push({
      from: Math.max(0, (start - 0.5) / k),
      to: Math.min(1, (start + values.length - 0.5) / k),
      vectors,
      height: vectors / values.length,
    });
  }
  // The value at a place in the sorted counts; the median of an even number averages two.
  const at = (place: number) => {
    let seen = 0;
    return count.findIndex((c) => (seen += c) > place);
  };
  const median = (at(Math.floor((scores.n - 1) / 2)) + at(Math.floor(scores.n / 2))) / 2 / k;
  return { bars, median, none: (count[0] ?? 0) / scores.n };
}

export type Group = "preserved" | "displaced" | "false";

export interface Neighbor {
  id: number;
  group: Group;
  /** Rank among the vectors, in full dimension, nearest first from 1. */
  spaceRank: number;
  /** Rank among the dots, on the map. */
  mapRank: number;
  similarity: number;
  /** The start of its text; missing or null without one. */
  excerpt?: string | null | undefined;
}

/**
 * One vector's neighbors at k. Preserved: among its k nearest in both spaces. Displaced: a true
 * neighbor that is not among its k nearest dots. False: among its k nearest dots, but not a true
 * neighbor. There are always as many false neighbors as displaced ones.
 */
export function neighborsAt(near: NeighborhoodResponse, k: number): Neighbor[] {
  const found: Neighbor[] = [];
  const { vectors, dots } = near;
  for (let i = 0; i < Math.min(k, near.k_max); i++) {
    const mapRank = vectors.other_ranks[i] ?? Number.NaN;
    found.push({
      id: vectors.ids[i] ?? -1,
      group: mapRank <= k ? "preserved" : "displaced",
      spaceRank: i + 1,
      mapRank,
      similarity: vectors.similarities[i] ?? Number.NaN,
      excerpt: vectors.excerpts?.[i],
    });
  }
  for (let i = 0; i < Math.min(k, near.k_max); i++) {
    const spaceRank = dots.other_ranks[i] ?? Number.NaN;
    if (spaceRank <= k) continue;
    found.push({
      id: dots.ids[i] ?? -1,
      group: "false",
      spaceRank,
      mapRank: i + 1,
      similarity: dots.similarities[i] ?? Number.NaN,
      excerpt: dots.excerpts?.[i],
    });
  }
  return found;
}
