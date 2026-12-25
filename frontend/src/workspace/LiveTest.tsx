import { useState } from "react";
import { type LiveSearchRequest, type LiveSearchResponse, type StoredDataset, api } from "../api";
import { TextList } from "../playground/MissCost";
import { type RequestState, useRequest } from "../useRequest";
import { Skeleton, Waiting } from "../waiting";
import { KeyForm } from "./KeyForm";
import { TextField } from "./fields";

const TITLE = "Your real database";
const MAX_EF = 10_000;
const count = (n: number) => n.toLocaleString("en-US");

/** The search on the page that the live test repeats in the user's database. */
export type LiveSearch = Omit<LiveSearchRequest, "hnsw_ef">;

/** What the user's app sends as hnsw_ef: null when it sends none, undefined for no valid value. */
export function appEf(typed: string): number | null | undefined {
  const value = typed.trim();
  if (value === "") return null;
  return /^\d{1,5}$/.test(value) && Number(value) >= 1 && Number(value) <= MAX_EF ? Number(value) : undefined;
}

/** What the real database lost, in one line. */
export function liveSentence({ exact }: LiveSearchResponse): string {
  const lost = exact.filter((text) => text.lost);
  if (exact.length === 0) return "Your Qdrant holds no texts now.";
  if (lost.length === 0) return `Your Qdrant found all ${exact.length} texts that its exact search found.`;
  return `Your Qdrant lost ${lost.length} of ${exact.length} texts. The best lost text was rank ${lost[0]?.rank}.`;
}

/** The texts that the real database found and lost, and what its numbers stand for. */
export function LiveAnswer({ dataset, answer }: { dataset: StoredDataset; answer: LiveSearchResponse }) {
  const { exact, instead, n_points, n_indexed } = answer;
  const lost = exact.some((text) => text.lost);
  return (
    <>
      <p className="miss-sentence">{liveSentence(answer)}</p>
      {n_points !== null && n_indexed !== null && (
        <p className="note">
          {n_indexed > 0
            ? `Your Qdrant says that it holds ${count(n_points)} vectors, ${count(n_indexed)} of them in its HNSW index.`
            : `Your Qdrant says that it has no HNSW index for this data yet${
                lost ? "." : ": it compares every vector, so it loses nothing. It builds one when the data grows."
              }`}
          {n_points !== dataset.n_vectors &&
            ` The copy holds ${count(dataset.n_vectors)} vectors, so your data may have changed since. This answer is from your data as it is now.`}
        </p>
      )}
      <div className="miss-lists">
        <div>
          <h4>Exact search in your Qdrant, best first</h4>
          <TextList texts={exact.map((text) => ({ ...text, kind: text.lost ? "lost" : "found" }))} />
        </div>
        {instead.length > 0 && (
          <div>
            <h4>Your Qdrant gave these instead</h4>
            <TextList texts={instead.map((text) => ({ ...text, kind: "approx-only" }))} />
          </div>
        )}
      </div>
      <p className="note">
        This is one search: the next one can lose more or fewer texts. If your app uses filters, hybrid search or a
        reranker, its results differ. The number after each mark is the score that Qdrant gives.
      </p>
    </>
  );
}

/** The last click on the button: the search it was for, and how many times it was clicked. */
interface Click {
  search: string;
  times: number;
}

/** What the card shows for the search on the page. Another search takes an old answer away. */
export function onScreen(
  search: string | null,
  click: Click | null,
  request: RequestState<LiveSearchResponse>,
): { waiting?: true; error?: string; answer?: LiveSearchResponse } {
  if (search === null || click?.search !== search) return {};
  if (request.loading) return { waiting: true };
  if (request.error !== undefined) return { error: request.error };
  return request.dataKey === requestKey(click) ? { answer: request.data } : { waiting: true };
}

const requestKey = ({ search, times }: Click) => `${search}|${times}`;

/**
 * Sends the search on the page to the database that the copy came from, when the user asks for it,
 * and shows what that database lost.
 */
export function LiveTest({
  dataset,
  search,
  ef,
  onEf,
}: {
  dataset: StoredDataset;
  /** The search on the page; null while there is none. */
  search: LiveSearch | null;
  /** The hnsw_ef that the user's app sends, as typed. */
  ef: string;
  onEf: (ef: string) => void;
}) {
  const hnsw_ef = appEf(ef);
  const wanted = search && hnsw_ef !== undefined ? { ...search, hnsw_ef } : null;
  const wantedKey = wanted && JSON.stringify(wanted);
  const [click, setClick] = useState<Click | null>(null);
  const request = useRequest(
    click !== null && click.search === wantedKey ? requestKey(click) : null,
    (signal) => api.liveSearch(dataset.name, wanted!, signal),
    0,
  );
  const { live, question_model: model } = dataset;
  if (live === null) return null;
  if (live.problem !== null) {
    return (
      <section className="card live" aria-label={TITLE}>
        <h3>{TITLE}</h3>
        <p className="note">There is no live test here: {live.problem}.</p>
      </section>
    );
  }
  const test = () => wantedKey !== null && setClick({ search: wantedKey, times: (click?.times ?? 0) + 1 });
  const { waiting, error, answer } = onScreen(wantedKey, click, request);
  const modelHost = search?.question !== undefined ? (model?.host ?? null) : null;
  return (
    <section className="card live" aria-label={TITLE} aria-busy={waiting ?? false}>
      <h3>{TITLE}</h3>
      <p className="note">
        {search === null
          ? `First ask a question or click the map. Then you can send the same search to ${live.host}.`
          : `The search above runs on the copy. The button sends 2 searches to ${live.host}: one like your app does, and an exact one that compares every vector there. It only reads.${
              modelHost === null ? "" : ` Your question goes to ${modelHost} once more.`
            }`}
      </p>
      <div className="fields">
        <TextField
          label="hnsw_ef that your app sends"
          value={ef}
          onChange={onEf}
          placeholder="empty: your app sends none"
          hint={
            hnsw_ef === undefined
              ? `Type a whole number from 1 to ${count(MAX_EF)}, or nothing.`
              : "How many candidates Qdrant keeps while it searches. Without a value, it uses its own."
          }
        />
        <button type="button" className="button" disabled={wanted === null || waiting} onClick={test}>
          Test this search on my Qdrant
        </button>
      </div>
      <div role="status">
        {waiting && (
          <p className="note">
            <Waiting>Asking {live.host}…</Waiting>
          </p>
        )}
        {error !== undefined && <p className="problem">No answer: {error}</p>}
      </div>
      {error !== undefined && (
        <KeyForm host={live.host} give={(key) => api.giveSourceKey(dataset.name, key)} onGiven={test}>
          Use this key and test again
        </KeyForm>
      )}
      {waiting && <Skeleton rows={Math.min(search?.k ?? 0, 10)} />}
      {answer && <LiveAnswer dataset={dataset} answer={answer} />}
    </section>
  );
}
