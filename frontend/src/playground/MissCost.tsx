import { type FocusEvent, useEffect, useRef } from "react";
import type { QuestionModel, SearchResponse } from "../api";
import { Skeleton, Waiting } from "../waiting";
import { INDEX } from "./Results";

/** What a search returns: chunks of text, or bare vectors for data without text. */
const nounOf = ({ passages }: SearchResponse) => (passages ? "chunk" : "vector");

/**
 * What the approximate search missed, in one line: how many of the nearest, and the rank of the
 * best one. The nearest are those of exact search.
 */
export function missSentence(result: SearchResponse): string {
  const { k, exact, missed_ids, approx_index } = result;
  const { name } = INDEX[approx_index];
  const noun = nounOf(result);
  if (k === 1) return `${name} ${missed_ids.length === 0 ? "found" : "missed"} the nearest ${noun}.`;
  if (missed_ids.length === 0) return `${name} found all ${k} nearest ${noun}s.`;
  const best = Math.min(...missed_ids.map((id) => exact.ids.indexOf(id))) + 1;
  return `${name} missed ${missed_ids.length} of the ${k} nearest ${noun}s. The best of them has rank ${best}.`;
}

/**
 * Below this cosine similarity, the best text is seldom an answer. BGE-M3 gives any two texts some
 * similarity, so there is no exact limit: chosen in a probe with typed questions on one set of
 * texts, and used only for a hint. Other models have other similarities, so they get no hint.
 */
const WEAK_SIMILARITY = 0.5;

/** A hint that the texts may hold no answer to the question; undefined when one is close to it. */
export function weakMatch(result: SearchResponse, model: QuestionModel | null): string | undefined {
  const best = result.exact.scores[0];
  const own = model !== null && model.host !== null;
  if (own || result.embed_ms === null || best === undefined || best >= WEAK_SIMILARITY) return undefined;
  return (
    `No text is close to this question (best similarity ${best.toFixed(2)}). The texts may hold no answer to it, ` +
    "and then a lost text costs little."
  );
}

type Kind = "found" | "missed" | "approx-only";

/** The marks of the map and the table of results: a shape and a word, never color alone. */
const CHIP: Record<Kind, string> = { found: "correct", missed: "missed", "approx-only": "approx-only" };

/** One result of a list. */
export interface ListedText {
  /** Its place in the list that it comes from. */
  rank: number;
  score: number;
  /** null when the source had no text for it, undefined when the data has no texts at all. */
  text: string | null | undefined;
  kind: Kind;
  /** The id that the map and the tables show; missing for a result of another database. */
  id?: number;
}

/** What links a list to the map: each shows the result that the other one points at. */
export interface Pointing {
  /** The result under the pointer on the map. */
  active?: number | null;
  /** The pointer or the focus is on a result of the list; null when it leaves it. */
  onPoint?: (id: number | null) => void;
}

/** The results of a search, one row each: rank, the start of the text, and the score on the right. */
export function TextList({
  texts,
  digits = 2,
  active,
  onPoint,
}: {
  texts: readonly ListedText[];
  /** Digits of a score after the point. */
  digits?: number;
} & Pointing) {
  // A click leaves the focus on a result: the map goes on showing it when the pointer leaves.
  const focused = useRef<number | null>(null);
  const focus = (id: number | null) => {
    focused.current = id;
    onPoint?.(id);
  };
  return (
    <ol className="texts">
      {texts.map(({ rank, score, text, kind, id }) => {
        const line = (
          <>
            <span className="texts-rank">{String(rank).padStart(2, "0")}</span>
            {kind === "found" && <span className="hidden-label">found</span>}
            <span className="texts-start">
              {text === undefined ? <code>id {id}</code> : text || <em>no text in the source</em>}
            </span>
            {text && id !== undefined && <code className="texts-id">id {id}</code>}
            <span className="texts-score">
              {score.toFixed(digits)}
              {/* Found is the rule; only what differs has its mark and its word. */}
              {kind !== "found" && <span className={`status ${CHIP[kind]}`}>{kind}</span>}
            </span>
          </>
        );
        const link = onPoint &&
          id !== undefined && {
            onPointerEnter: () => onPoint(id),
            onPointerLeave: () => onPoint(focused.current),
            onFocus: () => focus(id),
            onBlur: (event: FocusEvent) => {
              if (!event.currentTarget.contains(event.relatedTarget)) focus(null);
            },
          };
        return (
          // With the text: one that the user unfolded must not leave another one unfolded after a search.
          <li
            key={`${rank} ${id} ${text}`}
            data-kind={kind}
            data-active={id !== undefined && id === active ? "" : undefined}
            {...link}
          >
            {text ? (
              <details>
                <summary>{line}</summary>
                {/* Can scroll, so it takes the focus: the keyboard scrolls it too. */}
                <div className="texts-whole" tabIndex={0}>
                  {text}
                </div>
              </details>
            ) : (
              <div className="texts-line">{line}</div>
            )}
          </li>
        );
      })}
    </ol>
  );
}

const TITLE = "Retrieved chunks";

/** The place of the chunks before the first search. */
export function TextsPlaceholder({ k }: { k: number }) {
  return (
    <section className="miss-cost" aria-label={TITLE}>
      <header className="side-head">
        <h2>{TITLE}</h2>
      </header>
      <p className="note">
        {`The ${k} nearest chunks appear here after a search. Those that the approximate search misses are marked.`}
      </p>
    </section>
  );
}

/** The place of the texts while they are searched. The question box says what happens. */
export function MissCostSkeleton({ rows }: { rows: number }) {
  return (
    <section className="miss-cost" aria-label={TITLE}>
      <header className="side-head">
        <h2>{TITLE}</h2>
      </header>
      <Skeleton rows={rows} />
    </section>
  );
}

interface Span {
  top: number;
  bottom: number;
}

/** How far a list must scroll until a row of it lies in the part that is seen; 0 when it does. */
export function toReveal(seen: Span, row: Span): number {
  if (row.top < seen.top) return row.top - seen.top;
  return Math.max(0, row.bottom - seen.bottom);
}

/** Scroll the list, and never the page, until this result is in sight. */
function reveal(row: Element): void {
  const list = row.closest(".side-results");
  if (!list) return;
  const { top, bottom } = list.getBoundingClientRect();
  // The title of the list stays on top of it and covers what is under it.
  const title = row.closest(".miss-cost")?.querySelector(".side-head")?.getBoundingClientRect().bottom ?? top;
  list.scrollTop += toReveal({ top: Math.max(top, title), bottom }, row.getBoundingClientRect());
}

/**
 * The results of one search: everything exact search found, with the missed ones marked, and what
 * took their places. Chunks open to their whole text; data without text shows the ids.
 */
export function MissCost({
  result,
  loading,
  warning,
  active = null,
  onPoint,
}: {
  result: SearchResponse;
  loading: boolean;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
} & Pointing) {
  const section = useRef<HTMLElement>(null);
  useEffect(() => {
    const row = active === null ? null : section.current?.querySelector("[data-active]");
    if (row) reveal(row);
  }, [active]);

  const texts = result.passages && new Map(result.passages.map((p) => [p.row, p.text]));
  const noun = nounOf(result);
  // Distances between near points are small.
  const digits = result.metric === "cosine" ? 2 : 4;
  const { name } = INDEX[result.approx_index];
  const missed = new Set(result.missed_ids);
  const incorrect = new Set(result.incorrect_ids);
  const listed = (list: SearchResponse["exact"], kind: (id: number) => Kind): ListedText[] =>
    list.ids.map((id, i) => ({
      rank: i + 1,
      score: list.scores[i] ?? Number.NaN,
      text: texts ? (texts.get(id) ?? null) : undefined,
      kind: kind(id),
      id,
    }));
  const exact = listed(result.exact, (id) => (missed.has(id) ? "missed" : "found"));
  const instead = listed(result.approx, () => "approx-only").filter((_, i) => incorrect.has(result.approx.ids[i] ?? -1));

  return (
    <section className="miss-cost" aria-busy={loading} ref={section}>
      <header className="side-head">
        <h2>Retrieved {noun}s</h2>
        <span className="count">{result.k}</span>
        {result.metric === "cosine" ? (
          <span className="side-order" title="Cosine similarity, the closest first: higher is closer">
            Cosine <i aria-hidden="true">↓</i>
          </span>
        ) : (
          <span className="side-order" title="Euclidean distance, the closest first: lower is closer">
            Distance <i aria-hidden="true">↑</i>
          </span>
        )}
      </header>
      {loading && (
        <p className="note">
          <Waiting late>Searching again. These {noun}s are from the search before.</Waiting>
        </p>
      )}
      <p className="miss-sentence">{missSentence(result)}</p>
      {warning && <p className="hint-warning">{warning}</p>}
      <div className="miss-lists">
        <div>
          {(instead.length > 0 || result.empty_slots > 0) && <h4>Nearest by exact search</h4>}
          <TextList texts={exact} digits={digits} active={active} onPoint={onPoint} />
        </div>
        {(instead.length > 0 || result.empty_slots > 0) && (
          <div>
            <h4>Returned by {name} instead</h4>
            <TextList texts={instead} digits={digits} active={active} onPoint={onPoint} />
            {result.empty_slots > 0 && (
              <p className="note">
                {result.empty_slots} result slots stayed empty: the scanned cells held too few vectors.
              </p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
