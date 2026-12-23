import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { QuestionModel, SearchResponse } from "../api";
import { MetricsBar, NeighborTable } from "./Results";

const timing = { median: 12.34, min: 10, max: 150 };

const HNSW: SearchResponse = {
  metric: "l2",
  k: 3,
  query: [0.1, 0.2],
  approx_index: "hnsw",
  exact: { ids: [5, 7, 9], scores: [0.1, 0.2, 0.3] },
  approx: { ids: [5, 9, 11], scores: [0.1, 0.3, 0.4] },
  matched_ids: [5, 9],
  missed_ids: [7],
  incorrect_ids: [11],
  recall: 2 / 3,
  map_recall: null,
  n_searched: 5,
  positions: null,
  empty_slots: 0,
  ivf: null,
  embed_ms: null,
  passages: null,
  timing_us: { exact: timing, approx: timing, repeats: 25 },
};

const IVF: SearchResponse = {
  ...HNSW,
  approx_index: "ivf",
  approx: { ids: [5], scores: [0.1] },
  matched_ids: [5],
  missed_ids: [7, 9],
  incorrect_ids: [],
  recall: 1 / 3,
  empty_slots: 2,
  ivf: {
    centroids: [
      [0, 0],
      [1, 1],
    ],
    cell_of_point: [0, 0, 1, 1, 1],
    searched_cells: [0],
    points_compared: 4,
  },
};

const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("MetricsBar", () => {
  it("shows recall, the three outcome counts and both latencies", () => {
    const shown = text(renderToStaticMarkup(<MetricsBar result={HNSW} loading={false} />));

    expect(shown).toContain("Recall@3 0.67");
    expect(shown).toContain("correct 2");
    expect(shown).toContain("missed 1");
    expect(shown).toContain("approx-only 1");
    expect(shown).toContain("HNSW search (IndexHNSWFlat) 12.3 µs 10.0–150 µs");
    expect(shown).not.toContain("empty slots");
    expect(shown).not.toContain("IVF distances");
  });

  it("adds empty slots and IVF distance counts for IVF", () => {
    const shown = text(renderToStaticMarkup(<MetricsBar result={IVF} loading={false} />));

    expect(shown).toContain("empty slots 2");
    expect(shown).toContain("IVF distances computed 4 exact search: 5");
    expect(shown).toContain("every cell center (2) plus every point in the 1 scanned cells");
  });
});

describe("the time to embed a question", () => {
  it("is shown next to the search times, and only for a question", () => {
    const bar = (result: SearchResponse, model: QuestionModel) =>
      text(renderToStaticMarkup(<MetricsBar result={result} loading={false} model={model} />));
    const bge = { name: "bge-m3-int8", host: null };
    const own = { name: "my-model", host: "localhost:11434" };

    expect(bar({ ...HNSW, embed_ms: 45.67 }, bge)).toContain("Question to vector (BGE-M3) 45.7 ms");
    expect(bar({ ...HNSW, embed_ms: 45.67 }, bge)).not.toContain("with the network");
    expect(bar({ ...HNSW, embed_ms: 45.67 }, own)).toContain("(my-model) 45.7 ms measured once, with the network");
    expect(bar(HNSW, bge)).not.toContain("Question to vector");
  });
});

describe("NeighborTable", () => {
  it("marks each exact neighbor as found or missed and each result as correct, approx-only or empty", () => {
    const rows = renderToStaticMarkup(<NeighborTable result={IVF} />)
      .split("<tr>")
      .slice(2)
      .map(text);

    expect(rows).toHaveLength(3);
    expect(rows[0]).toContain("found");
    expect(rows[0]).toContain("correct");
    expect(rows[1]).toContain("missed");
    expect(rows[1]).toContain("empty");
    expect(text(renderToStaticMarkup(<NeighborTable result={HNSW} />))).toContain("approx-only");
  });
});

describe("cosine results on a stored dataset", () => {
  const COSINE: SearchResponse = { ...HNSW, metric: "cosine" };

  it("labels similarities, not distances, and names the inner-product index", () => {
    const table = renderToStaticMarkup(<NeighborTable result={COSINE} />);
    expect(table).toContain("cosine similarity, higher is closer");
    expect(table).toContain("Exact similarity");
    expect(table).not.toContain("Euclidean");
    const bar = renderToStaticMarkup(<MetricsBar result={COSINE} loading={false} />);
    expect(bar).toContain("IndexFlatIP");
    expect(bar).not.toContain("2-D and 3-D searches");
  });

  it("keeps Euclidean labels for synthetic data", () => {
    expect(renderToStaticMarkup(<NeighborTable result={HNSW} />)).toContain("Euclidean distance");
    expect(renderToStaticMarkup(<MetricsBar result={HNSW} loading={false} />)).toContain("IndexFlatL2");
  });
});
