import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { SearchResponse } from "../api";
import { textOf } from "./fixtures";
import {
  type ListRelevance,
  MissCost,
  MissCostSkeleton,
  SortBy,
  TextsPlaceholder,
  missSentence,
  toReveal,
  weakMatch,
} from "./MissCost";

const timing = { median: 1, min: 1, max: 1 };

/** Exact search finds 5, 7, 9; HNSW finds 5, 9 and 11: it lost 7, the second best. */
const RESULT: SearchResponse = {
  metric: "cosine",
  k: 3,
  query: [0.1, 0.2],
  approx_index: "hnsw",
  exact: { ids: [5, 7, 9], scores: [0.91, 0.82, 0.73] },
  approx: { ids: [5, 9, 11], scores: [0.91, 0.73, 0.64] },
  matched_ids: [5, 9],
  missed_ids: [7],
  incorrect_ids: [11],
  recall: 2 / 3,
  map_recall: 0,
  n_searched: 5,
  positions: null,
  empty_slots: 0,
  ivf: null,
  embed_ms: null,
  passages: [
    { row: 5, id: "a", text: "about rivers" },
    { row: 7, id: "b", text: "about <b>lakes</b>" },
    { row: 9, id: "c", text: null },
    { row: 11, id: "d", text: "about trees" },
  ],
  timing_us: { exact: timing, approx: timing, repeats: 1 },
};
const PERFECT: SearchResponse = {
  ...RESULT,
  approx: RESULT.exact,
  matched_ids: [5, 7, 9],
  missed_ids: [],
  incorrect_ids: [],
  recall: 1,
};

const panel = (result: SearchResponse) => renderToStaticMarkup(<MissCost result={result} loading={false} />);
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("missSentence", () => {
  it("counts the missed chunks and gives the rank of the best of them", () => {
    expect(missSentence(RESULT)).toBe("HNSW missed 1 of the 3 nearest chunks. The best of them has rank 2.");
    expect(missSentence({ ...RESULT, approx_index: "ivf" })).toContain("IVF missed 1 of the 3");
  });

  it("takes the best rank, not the first id in the list", () => {
    const lost = { ...RESULT, matched_ids: [9], missed_ids: [7, 5] };
    expect(missSentence(lost)).toBe("HNSW missed 2 of the 3 nearest chunks. The best of them has rank 1.");
  });

  it("says when nothing was missed", () => {
    expect(missSentence(PERFECT)).toBe("HNSW found all 3 nearest chunks.");
  });

  it("speaks of one chunk when the user asks for one", () => {
    expect(missSentence({ ...PERFECT, k: 1 })).toBe("HNSW found the nearest chunk.");
    expect(missSentence({ ...RESULT, k: 1, exact: { ids: [7], scores: [0.82] } })).toBe("HNSW missed the nearest chunk.");
  });

  it("speaks of vectors when the data has no text", () => {
    expect(missSentence({ ...PERFECT, passages: null })).toBe("HNSW found all 3 nearest vectors.");
  });
});

describe("weakMatch", () => {
  const BGE = { name: "bge-m3-int8", host: null };
  const asked = (best: number): SearchResponse => ({
    ...RESULT,
    embed_ms: 45,
    exact: { ids: [5, 7, 9], scores: [best, 0.4, 0.3] },
  });

  it("warns when no text is close to the question", () => {
    expect(weakMatch(asked(0.49), BGE)).toContain("No text is close to this question (best similarity 0.49)");
    expect(weakMatch(asked(0.49), BGE)).toContain("may hold no answer");
  });

  it("says nothing when a text is close", () => {
    expect(weakMatch(asked(0.5), BGE)).toBeUndefined();
    expect(weakMatch(asked(0.75), BGE)).toBeUndefined();
  });

  it("judges only questions: a clicked spot has no answer to miss", () => {
    expect(weakMatch({ ...asked(0.2), embed_ms: null }, BGE)).toBeUndefined();
  });

  it("does not judge another model by the limit of BGE-M3", () => {
    expect(weakMatch(asked(0.2), { name: "mine", host: "localhost:11434" })).toBeUndefined();
  });
});

describe("MissCost", () => {
  it("lists the exact chunks in order and marks the missed ones", () => {
    const shown = text(panel(RESULT));
    expect(shown).toMatch(/01 found about rivers id 5 0\.91 .*02 about .*lakes.* id 7 0\.82 missed .*03 found .* 0\.73 /);
  });

  it("names the two lists only when they differ", () => {
    expect(text(panel(RESULT))).toContain("Nearest by exact search");
    expect(text(panel(PERFECT))).not.toContain("Nearest by exact search");
  });

  it("says in which direction the scores go", () => {
    expect(panel(RESULT)).toContain('title="Cosine similarity, the closest first: higher is closer"');
    expect(panel({ ...RESULT, metric: "l2" })).toContain('title="Euclidean distance, the closest first: lower is closer"');
  });

  it("opens a chunk to its whole text and its id, which the map and the tables show too", () => {
    const [, row = "", whole = ""] = /<details><summary>(.*?)<\/summary>(.*?)<\/details>/s.exec(panel(RESULT)) ?? [];
    expect(text(whole)).toContain("about rivers");
    // In the row, but in sight only while the chunk is open.
    expect(row).toContain('<code class="texts-id">id 5</code>');
  });

  it("lists what came in instead, with its rank in the approximate list", () => {
    const shown = text(panel(RESULT));
    expect(shown).toMatch(/Returned by HNSW instead.* 03 about trees id 11 0\.64 approx-only/);
    expect(text(panel(PERFECT))).not.toContain("instead");
  });

  it("shows a stored text as text, never as markup", () => {
    expect(panel(RESULT)).toContain("about &lt;b&gt;lakes&lt;/b&gt;");
  });

  it("says when the source had no text for a vector", () => {
    expect(text(panel(RESULT))).toContain("03 found no text in the source 0.73");
  });

  it("warns next to the texts when none is close to the question, and only then", () => {
    const warned = (warning?: string) =>
      renderToStaticMarkup(<MissCost result={RESULT} loading={false} warning={warning} />);
    expect(warned("No text is close.")).toContain("No text is close.");
    expect(warned()).not.toContain("hint-warning");
  });

  it("lists the ids for data without text, and says what the score is", () => {
    const stored = panel({ ...RESULT, passages: null });
    expect(text(stored)).toMatch(/Retrieved vectors 3 Cosine.*01 found id 5 0\.91 .*02 id 7 0\.82 missed .*instead.*03 id 11 0\.64 approx-only /);
    // Nothing more to read, so nothing opens.
    expect(stored).not.toContain("<details");
  });

  it("gives distances enough digits: near points differ only in the third", () => {
    const near = { ...RESULT, passages: null, metric: "l2" as const, exact: { ids: [5, 7, 9], scores: [0.0031, 0.0058, 0.0104] } };
    expect(text(panel(near))).toMatch(/Retrieved vectors 3 Distance.*01 found id 5 0\.0031 .*02 id 7 0\.0058 missed /);
  });

  it("lights up the chunk whose mark is under the pointer on the map, and no other", () => {
    const lit = (active: number | null) =>
      renderToStaticMarkup(<MissCost result={RESULT} loading={false} active={active} />).match(/<li[^>]*data-active[^>]*>.*?<\/li>/gs) ?? [];
    expect(lit(7)).toHaveLength(1);
    expect(text(lit(7)[0] ?? "")).toMatch(/^ 02 .* 0\.82 missed /);
    expect(lit(null)).toHaveLength(0);
  });

  it("says that the empty slots of IVF brought no text", () => {
    const empty = { ...RESULT, approx_index: "ivf" as const, approx: { ids: [5], scores: [0.91] }, incorrect_ids: [], empty_slots: 2 };
    expect(text(panel(empty))).toContain("2 result slots stayed empty");
  });
});

describe("MissCost with the predicted relevance", () => {
  const RATED: ListRelevance = {
    ratings: { relevance: new Map([[5, 0.12], [7, 0.97], [9, null], [11, 0.413]]), complete: true },
    order: "cosine",
    onOrder: () => {},
    onRetry: () => {},
    onAccount: () => {},
  };
  /** Only chunk 5 has its number yet. */
  const PARTLY = { relevance: new Map([[5, 0.12]]), complete: false };
  const rated = (more: Partial<ListRelevance> = {}, props: { warning?: string; result?: SearchResponse } = {}) =>
    renderToStaticMarkup(<MissCost result={RESULT} loading={false} relevance={{ ...RATED, ...more }} {...props} />);
  const rows = (html: string) => (html.match(/<li.*?<\/li>/gs) ?? []).map((row) => text(row).trim());

  it("shows both numbers of every chunk, and a dash for one without text", () => {
    expect(rows(rated())).toEqual([
      expect.stringMatching(/^01 found about rivers id 5 relevance 0\.12 cosine 0\.91/),
      expect.stringMatching(/^02 about .* id 7 relevance 0\.97 cosine 0\.82 missed/),
      expect.stringMatching(/^03 found no text in the source relevance – cosine 0\.73/),
      expect.stringMatching(/^03 about trees id 11 relevance 0\.41 cosine 0\.64 approx-only/),
    ]);
  });

  it("shows nothing of it while it is off", () => {
    expect(panel(RESULT)).not.toMatch(/relevan/i);
  });

  it("marks a relevant chunk that the index missed, in words too, and no other", () => {
    const marked = (html: string) => (html.match(/<li[^>]* data-lost[^>]*>.*?<\/li>/gs) ?? []).map(text);
    expect(marked(rated())).toEqual([expect.stringMatching(/id 7 .* missed, relevant/)]);
    expect(text(rated()).match(/, relevant/g)).toHaveLength(1);
    // Relevant but found, and missed but not relevant: neither is a loss.
    const other = { relevance: new Map([[5, 0.97], [7, 0.12], [9, null], [11, 0.99]]), complete: true };
    expect(marked(rated({ ratings: other }))).toEqual([]);
    expect(text(rated({ ratings: other }))).not.toContain(", relevant");
  });

  it("sorts by relevance: one list of both searches, with the place of each chunk in it", () => {
    const html = rated({ order: "relevance" });
    expect(rows(html)).toEqual([
      expect.stringMatching(/^01 about .* id 7 .* missed, relevant/),
      expect.stringMatching(/^02 about trees id 11 .* approx-only/),
      expect.stringMatching(/^03 found about rivers id 5 relevance 0\.12/),
      expect.stringMatching(/^04 found no text in the source relevance –/),
    ]);
    expect(text(html)).toContain("Chunks of both searches, the most relevant first");
    expect(text(html)).not.toMatch(/Nearest by exact search|instead/);
  });

  it("needs no name for the one list when both searches agree", () => {
    const html = rated({ order: "relevance" }, { result: PERFECT });
    expect(rows(html)).toHaveLength(3);
    expect(text(html)).not.toContain("both searches");
  });

  it("still says that slots of IVF stayed empty", () => {
    const empty = { ...RESULT, approx_index: "ivf" as const, approx: { ids: [5], scores: [0.91] }, incorrect_ids: [], empty_slots: 2 };
    expect(text(rated({ order: "relevance" }, { result: empty }))).toContain("2 result slots stayed empty");
  });

  it("says what the relevance means for the loss, in the place of the hint by similarity", () => {
    const html = rated({}, { warning: "No text is close." });
    expect(text(html)).toContain("HNSW missed 1 of the 3 nearest chunks. The best of them has rank 2.");
    expect(html).toContain(
      '<p data-mark="lost">HNSW missed the most relevant chunk (0.97). The best one that it returned has 0.41.</p>',
    );
    expect(html).not.toContain("No text is close.");
  });

  it("waits for new chunks: the known numbers stay, and nothing is said about the loss yet", () => {
    const html = rated({ ratings: PARTLY }, { warning: "No text is close." });
    expect(text(html)).toContain("Rating the relevance of the chunks…");
    expect(rows(html)[0]).toContain("relevance 0.12");
    expect(html.match(/class="skeleton-line"/g)).toHaveLength(3);
    expect(text(html)).not.toMatch(/most relevant chunk|rated as relevant/);
    expect(html).toContain("No text is close.");
  });

  it("says why there is no answer, and offers what the user can do", () => {
    const html = rated({ ratings: { ...PARTLY, error: "no capacity now" } }, { warning: "No text is close." });
    expect(text(html)).toContain("No relevance: no capacity now");
    expect(html).toMatch(/<button[^>]*>Try again<\/button>.*<button[^>]*>Check the account<\/button>/);
    expect(text(html)).not.toContain("Rating the relevance");
    expect(html).not.toContain("skeleton-line");
    expect(rows(html)[1]).toContain("relevance – cosine 0.82");
    expect(html).toContain("No text is close.");
  });

  it("names both numbers over their columns, and sorts by the one that is clicked", () => {
    const chosen: string[] = [];
    const sort = (order: "cosine" | "relevance") => SortBy({ order, onOrder: (by) => chosen.push(by) });
    const names = (order: "cosine" | "relevance") =>
      [...renderToStaticMarkup(sort(order)).matchAll(/aria-pressed="(\w+)">(.*?)<\/button>/g)].map(
        ([, pressed, name = ""]) => [text(name).trim(), pressed],
      );
    expect(names("cosine")).toEqual([["Relevance", "false"], ["↓ Cosine", "true"]]);
    expect(names("relevance")).toEqual([["↓ Relevance", "true"], ["Cosine", "false"]]);
    const buttons = sort("cosine").props.children as ReactElement<{ onClick: () => void }>[];
    for (const button of buttons) button.props.onClick();
    expect(chosen).toEqual(["relevance", "cosine"]);
  });
});

describe("the place of the chunks before the first search", () => {
  it("says what comes here", () => {
    const place = textOf(renderToStaticMarkup(<TextsPlaceholder k={10} />));
    expect(place).toContain("The 10 nearest chunks appear here after a search");
  });
});

describe("the texts while a search runs", () => {
  it("keeps their place before the first answer", () => {
    const html = renderToStaticMarkup(<MissCostSkeleton rows={10} />);
    expect(textOf(html)).toContain("Retrieved chunks");
    expect(html.match(/class="skeleton-line"/g)).toHaveLength(10);
  });

  it("says that the texts on screen are from the search before", () => {
    const shown = (loading: boolean) => renderToStaticMarkup(<MissCost result={RESULT} loading={loading} />);
    expect(shown(true)).toContain('aria-busy="true"');
    expect(textOf(shown(true))).toContain("These chunks are from the search before");
    expect(textOf(shown(false))).not.toContain("search before");
  });
});

describe("bringing a chunk into sight", () => {
  // The title of the list covers its first 60 pixels.
  const seen = { top: 160, bottom: 600 };

  it("moves the list by what is hidden, under its title or below its end", () => {
    expect(toReveal(seen, { top: 120, bottom: 200 })).toBe(-40);
    expect(toReveal(seen, { top: 560, bottom: 640 })).toBe(40);
  });

  it("leaves a chunk that is in sight where it is", () => {
    expect(toReveal(seen, { top: 160, bottom: 240 })).toBe(0);
    expect(toReveal(seen, { top: 520, bottom: 600 })).toBe(0);
  });
});
