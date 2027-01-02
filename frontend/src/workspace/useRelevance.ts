import { useState } from "react";
import {
  type RelevanceRequest,
  type RelevanceResponse,
  type RelevanceStatus,
  type SearchResponse,
  type StoredDataset,
  api,
} from "../api";
import { type Order, type Ratings, rowsToRate } from "../playground/relevance";
import { type RequestState, useRequest } from "../useRequest";

/** A slider passes many values until it stops: only the chunks of the last one are sent. */
const REST_MS = 400;

/** An answer of the model, and the question that it is for. */
export interface Answered {
  question: string;
  response: RelevanceResponse;
}

/**
 * The chunks that the model should rate now; null for none. A spot on the map has no words, so
 * only the results of a typed question can be rated.
 */
export function wantedChunks(
  on: boolean,
  question: string | null,
  result: SearchResponse | undefined,
): RelevanceRequest | null {
  return on && question !== null && result?.passages ? { question, rows: rowsToRate(result) } : null;
}

/**
 * What is known about the wanted chunks; `key` names the request for them. The numbers of a question
 * stay while new chunks are rated for it.
 */
export function ratingsOnScreen(
  wanted: RelevanceRequest | null,
  key: string | null,
  request: RequestState<Answered>,
): Ratings | undefined {
  if (wanted === null) return undefined;
  const known = request.data?.question === wanted.question ? request.data.response.chunks : [];
  const relevance = new Map(known.map((chunk) => [chunk.row, chunk.relevance]));
  const complete = wanted.rows.every((row) => relevance.has(row));
  return { relevance, complete, error: complete || request.errorKey !== key ? undefined : request.error };
}

/** The relevance of the chunks on screen, and what the user set for it. */
export interface RelevanceState {
  /** Where the chunks are rated; undefined until the server said it. */
  status: RelevanceStatus | undefined;
  /** The server knows an account, so one click is enough. */
  ready: boolean;
  /** Questions and chunks go to the provider. */
  on: boolean;
  turn: (on: boolean) => void;
  /** No question was typed, so there is nothing to rate. */
  unasked: boolean;
  /** Gives the account to the server and turns relevance on. */
  giveAccount: (accountId: string, apiToken: string) => Promise<void>;
  /** Missing while no chunk on screen can be rated. */
  ratings: Ratings | undefined;
  /** Chunks that the last answer needed at the provider; the others were rated before. */
  nSent: number;
  /** Ask once more after an error. */
  retry: () => void;
  order: Order;
  setOrder: (order: Order) => void;
  /** The part with these settings is open. */
  open: boolean;
  setOpen: (open: boolean) => void;
}

/**
 * The relevance of the chunks on screen to the typed question. It is off at first, and for every
 * dataset again. undefined where it cannot be used: for data that takes no questions, and on a
 * server that others can reach.
 */
export function useRelevance(
  { name, has_text, question_model }: StoredDataset,
  question: string | null,
  result: SearchResponse | undefined,
): RelevanceState | undefined {
  const usable = has_text && question_model !== null;
  const status = useRequest(usable ? "status" : null, api.relevanceStatus, 0);
  const [on, turn] = useState(false);
  const [given, setGiven] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [order, setOrder] = useState<Order>("cosine");
  const [open, setOpen] = useState(false);
  const wanted = wantedChunks(on, question, result);
  const key = wanted && `${JSON.stringify(wanted)}|${attempt}`;
  const request = useRequest(
    key,
    (signal) =>
      api.storedRelevance(name, wanted!, signal).then((response) => ({ question: wanted!.question, response })),
    REST_MS,
  );
  if (!usable || status.error !== undefined) return undefined;
  const retry = () => setAttempt((n) => n + 1);
  return {
    status: status.data,
    ready: given || (status.data?.ready ?? false),
    on,
    turn,
    unasked: question === null,
    giveAccount: (accountId, apiToken) =>
      api.giveRelevanceAccount(accountId, apiToken).then(() => {
        setGiven(true);
        turn(true);
        retry();
      }),
    ratings: ratingsOnScreen(wanted, key, request),
    nSent: request.data?.response.n_sent ?? 0,
    retry,
    order,
    setOrder,
    open,
    setOpen,
  };
}
