import type { QuestionModel, SearchResponse } from "../api";
import { Skeleton, Waiting } from "../waiting";
import { INDEX } from "./Results";

/**
 * What the fast search lost, in one line: how many texts, and how good the best one was. The best
 * texts are those of exact search.
 */
export function missSentence({ k, exact, missed_ids }: SearchResponse): string {
  if (k === 1) return `The fast search ${missed_ids.length === 0 ? "found" : "lost"} the best text.`;
  if (missed_ids.length === 0) return `The fast search found all ${k} best texts.`;
  const best = Math.min(...missed_ids.map((id) => exact.ids.indexOf(id))) + 1;
  return `The fast search lost ${missed_ids.length} of the ${k} best texts. The best lost one is number ${best}.`;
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

type Kind = "found" | "lost" | "approx-only";

/** The status chips of the results table: a shape and a word, never color alone. */
const CHIP: Record<Kind, string> = { found: "correct", lost: "missed", "approx-only": "approx-only" };

/** One text of a result list. */
export interface ListedText {
  /** Its place in the list that it comes from. */
  rank: number;
  score: number;
  /** null when the source had no text for it. */
  text: string | null;
  kind: Kind;
}

/** The texts of a search, each with its place, its mark and its score. */
export function TextList({ texts }: { texts: readonly ListedText[] }) {
  return (
    <ol className="texts">
      {texts.map(({ rank, score, text, kind }) => (
        // With the text: one that the user unfolded must not leave another one unfolded after a search.
        <li key={`${rank} ${text}`} data-kind={kind}>
          <details>
            <summary title="Show the whole text, or fold it">
              <span className="texts-rank">{rank}</span>
              <span className={`status ${CHIP[kind]}`}>{kind}</span>
              <span className="texts-score">{score.toFixed(2)}</span>
              <span className="texts-body">{text || <em>no text in the source</em>}</span>
            </summary>
          </details>
        </li>
      ))}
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
        {`Your best texts come here after you search, up to ${k}. The ones that a fast search loses are marked.`}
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

/**
 * The texts behind one search of a stored dataset: every text exact search found, with the lost
 * ones marked, and the texts that took their places.
 */
export function MissCost({
  result,
  loading,
  warning,
}: {
  result: SearchResponse;
  loading: boolean;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
}) {
  if (result.passages === null) return null;
  const texts = new Map(result.passages.map((p) => [p.row, p.text]));
  const { name } = INDEX[result.approx_index];
  const missed = new Set(result.missed_ids);
  const incorrect = new Set(result.incorrect_ids);
  const listed = (list: SearchResponse["exact"], kind: (id: number) => Kind): ListedText[] =>
    list.ids.map((id, i) => ({
      rank: i + 1,
      score: list.scores[i] ?? Number.NaN,
      text: texts.get(id) ?? null,
      kind: kind(id),
    }));
  const exact = listed(result.exact, (id) => (missed.has(id) ? "lost" : "found"));
  const instead = listed(result.approx, () => "approx-only").filter((_, i) => incorrect.has(result.approx.ids[i] ?? -1));

  return (
    <section className="miss-cost" aria-busy={loading}>
      <header className="side-head">
        <h2>{TITLE}</h2>
      </header>
      {loading && (
        <p className="note">
          <Waiting late>Searching again. These texts are from the search before.</Waiting>
        </p>
      )}
      <p className="miss-sentence">{missSentence(result)}</p>
      {warning && <p className="hint-warning">{warning}</p>}
      <div className="miss-lists">
        <div>
          <h4>The best texts, by exact search</h4>
          <TextList texts={exact} />
        </div>
        {(instead.length > 0 || result.empty_slots > 0) && (
          <div>
            <h4>The fast search ({name}) gave these instead</h4>
            <TextList texts={instead} />
            {result.empty_slots > 0 && (
              <p className="note">
                {result.empty_slots} result slots stayed empty: the scanned cells held too few vectors.
              </p>
            )}
          </div>
        )}
      </div>
      <p className="note">The number after each mark is the similarity (cosine): higher is closer.</p>
    </section>
  );
}
