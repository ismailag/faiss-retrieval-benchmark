import type { SearchResponse } from "../api";
import { INDEX } from "./Results";

/** What the approximate search lost, in one line: how many texts, and how good the best one was. */
export function missSentence(result: SearchResponse): string {
  const { name } = INDEX[result.approx_index];
  if (result.missed_ids.length === 0) return `${name} found all ${result.k} texts that exact search found.`;
  const best = Math.min(...result.missed_ids.map((id) => result.exact.ids.indexOf(id))) + 1;
  return `${name} lost ${result.missed_ids.length} of ${result.k} texts. The best lost text was rank ${best}.`;
}

/**
 * Below this cosine similarity, the best text is seldom an answer. BGE-M3 gives any two texts some
 * similarity, so there is no exact limit: chosen in a probe with typed questions on one set of
 * texts, and used only for a hint.
 */
const WEAK_SIMILARITY = 0.5;

/** A hint that the texts may hold no answer to the question; undefined when one is close to it. */
export function weakMatch(result: SearchResponse): string | undefined {
  const best = result.exact.scores[0];
  if (result.embed_ms === null || best === undefined || best >= WEAK_SIMILARITY) return undefined;
  return (
    `No text is close to this question (best similarity ${best.toFixed(2)}). The texts may hold no answer to it, ` +
    "and then a lost text costs little."
  );
}

type Kind = "found" | "lost" | "approx-only";

/** The status chips of the results table: a shape and a word, never color alone. */
const CHIP: Record<Kind, string> = { found: "correct", lost: "missed", "approx-only": "approx-only" };

interface Hit {
  id: number;
  rank: number;
  similarity: number;
  kind: Kind;
}

function hits(list: SearchResponse["exact"], kind: (id: number) => Kind): Hit[] {
  return list.ids.map((id, i) => ({ id, rank: i + 1, similarity: list.scores[i] ?? Number.NaN, kind: kind(id) }));
}

/**
 * The texts behind one search of a stored dataset: every text exact search found, with the lost
 * ones marked, and the texts that took their places.
 */
export function MissCost({
  result,
  loading,
  embedFrom,
}: {
  result: SearchResponse;
  loading: boolean;
  /** Set for a dataset with text that takes no questions yet: the dataset to embed. */
  embedFrom?: string;
}) {
  if (result.passages === null) return null;
  const texts = new Map(result.passages.map((p) => [p.row, p.text]));
  const { name } = INDEX[result.approx_index];
  const missed = new Set(result.missed_ids);
  const incorrect = new Set(result.incorrect_ids);
  const exact = hits(result.exact, (id) => (missed.has(id) ? "lost" : "found"));
  const instead = hits(result.approx, () => "approx-only").filter((hit) => incorrect.has(hit.id));

  const list = (items: Hit[]) => (
    <ol className="texts">
      {items.map((hit) => (
        <li key={hit.id} data-kind={hit.kind}>
          <details>
            <summary title="Show the whole text, or fold it">
              <span className="texts-rank">{hit.rank}</span>
              <span className={`status ${CHIP[hit.kind]}`}>{hit.kind}</span>
              <span className="texts-score">{hit.similarity.toFixed(2)}</span>
              <span className="texts-body">{texts.get(hit.id) || <em>no text in the source</em>}</span>
            </summary>
          </details>
        </li>
      ))}
    </ol>
  );

  return (
    <section id="texts" className="card miss-cost" style={{ opacity: loading ? 0.6 : 1 }}>
      <h3>Cost of a miss</h3>
      <p className="miss-sentence">{missSentence(result)}</p>
      <div className="miss-lists">
        <div>
          <h4>Exact search, best first</h4>
          {list(exact)}
        </div>
        {(instead.length > 0 || result.empty_slots > 0) && (
          <div>
            <h4>{name} gave these instead</h4>
            {list(instead)}
            {result.empty_slots > 0 && (
              <p className="note">
                {result.empty_slots} result slots stayed empty: the scanned cells held too few vectors.
              </p>
            )}
          </div>
        )}
      </div>
      <p className="note">
        The number after each mark is the cosine similarity.
        {embedFrom && (
          <>
            {" "}
            To ask questions in words, make BGE-M3 vectors from these texts:{" "}
            <code>
              vecbench data embed --from {embedFrom} --name {embedFrom}-bge
            </code>
          </>
        )}
      </p>
    </section>
  );
}
