/**
 * What the page does with the predicted relevance of chunks: which ones it asks for, their order,
 * and what it says about them. It never changes what a search found.
 */
import type { SearchResponse } from "../api";
import { INDEX } from "./Results";

/**
 * The relevance of chunks by their row, from 0 to 1, as a model predicts it. null for a chunk
 * without text; no entry for one that is not rated yet.
 */
export type Relevance = ReadonlyMap<number, number | null>;

/** What the page knows about the chunks on screen. */
export interface Ratings {
  relevance: Relevance;
  /** Every chunk on screen has its answer. */
  complete: boolean;
  /** Why the others have none; missing while the answer is on its way. */
  error?: string;
}

/** What the list of chunks is sorted by. */
export type Order = "cosine" | "relevance";

/** From here on, the page calls a chunk relevant: the middle of the scale, not a measured limit. */
export const RELEVANT = 0.5;

/** The number as the page shows it. All words about it use this one, so they never contradict it. */
const shown = (relevance: number) => Number(relevance.toFixed(2));

export function isRelevant(relevance: number | null | undefined): boolean {
  return typeof relevance === "number" && shown(relevance) >= RELEVANT;
}

/** The chunks to rate: all that one of the two searches returned, in an order that ranks do not change. */
export function rowsToRate({ exact, approx }: SearchResponse): number[] {
  return [...new Set([...exact.ids, ...approx.ids])].sort((a, b) => a - b);
}

/** The most relevant chunk first. Chunks without a number come last; equal ones keep their order. */
export function byRelevance<T extends { id?: number }>(chunks: readonly T[], relevance: Relevance): T[] {
  const value = ({ id }: T) => (id === undefined ? undefined : relevance.get(id)) ?? -1;
  return [...chunks].sort((a, b) => value(b) - value(a));
}

/** One line about the relevance of the chunks, and what it points at, if that needs attention. */
export interface Insight {
  text: string;
  /** The search lost a relevant chunk and returned none, or no chunk answers the question. */
  mark?: "lost" | "no-answer";
}

/** What the relevance says about the loss of the approximate search. Every chunk must be rated. */
export function insights(result: SearchResponse, relevance: Relevance): Insight[] {
  const { name } = INDEX[result.approx_index];
  const ratings = (ids: readonly number[]) =>
    ids.map((id) => relevance.get(id)).filter((value) => typeof value === "number").map(shown);
  const missed = ratings(result.missed_ids);
  const returned = ratings(result.approx.ids);
  if (missed.length + returned.length === 0) return [];
  const bestMissed = Math.max(...missed);
  const bestReturned = Math.max(...returned);
  const best = Math.max(bestMissed, bestReturned);
  if (best < RELEVANT) {
    const loss = missed.length > 0 ? ", and then a missed chunk costs little" : "";
    return [
      {
        text:
          `No chunk is rated as relevant (best ${best.toFixed(2)}). The texts may hold no answer${loss}. ` +
          "The model was made for English and Chinese, and reads only the start of a long chunk.",
        mark: "no-answer",
      },
    ];
  }

  const lines: Insight[] = [];
  const lost = missed.filter((value) => value >= RELEVANT).length;
  if (bestMissed > bestReturned) {
    const instead = returned.length > 0 ? ` The best one that it returned has ${bestReturned.toFixed(2)}.` : "";
    lines.push({
      text: `${name} missed the most relevant chunk (${bestMissed.toFixed(2)}).${instead}`,
      // Relevant chunks can lie close together, such as 0.99 and 0.98: no alarm for a gap between two.
      mark: bestReturned < RELEVANT ? "lost" : undefined,
    });
  } else if (lost > 0) {
    const which = lost === 1 ? `chunk (${bestMissed.toFixed(2)})` : `chunks (best ${bestMissed.toFixed(2)})`;
    lines.push({
      text: `${name} missed ${lost} relevant ${which}, but it returned one that is rated at least as high (${bestReturned.toFixed(2)}).`,
    });
  } else if (missed.length > 0) {
    lines.push({
      text: `No missed chunk is rated as relevant (best ${bestMissed.toFixed(2)}), so the loss likely costs little.`,
    });
  }

  const place = result.exact.ids.findIndex((id) => isRelevant(relevance.get(id))) + 1;
  if (place === 0) {
    lines.push({ text: "Exact search does not return a relevant chunk: others are nearer by cosine." });
  } else if (place > 1) {
    lines.push({ text: `Cosine puts the first relevant chunk only at number ${place}.` });
  }
  return lines;
}
