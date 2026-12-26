import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { QuestionModel, SearchResponse } from "../api";
import { MetricStrip, MetricsBar, NeighborTable, duration, queryMetrics, speedup } from "./Results";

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

describe("the notes under all numbers of a query", () => {
  const notes = (result: SearchResponse) => text(renderToStaticMarkup(<MetricsBar result={result} loading={false} />));

  it("say what each main number is, and that they are no benchmark", () => {
    expect(notes(HNSW)).toContain("Recall: the share of the true nearest neighbors, found by exact search");
    expect(notes(HNSW)).toContain("median and min–max of 25 alternating repeats");
    expect(notes(HNSW)).toContain("Speedup: exact median over approximate median, shown only when");
    expect(notes(HNSW)).toContain("Not a benchmark");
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

describe("speedup", () => {
  const time = (median: number, min: number, max: number) => ({ median, min, max });

  it("compares the medians when the usual fast search beats every exact one", () => {
    // One slow repeat does not hide it.
    expect(speedup({ exact: time(1770, 1177, 11_883), approx: time(790, 527, 36_905), repeats: 25 })).toBeCloseTo(2.24);
  });

  it("is below 1 when every fast search is slower than the usual exact one", () => {
    expect(speedup({ exact: time(10, 9, 12), approx: time(40, 20, 60), repeats: 25 })).toBe(0.25);
  });

  it("does not exist when the times overlap", () => {
    expect(speedup({ exact: time(100, 70, 130), approx: time(80, 60, 110), repeats: 25 })).toBeNull();
    expect(speedup({ exact: time(12, 10, 15), approx: time(12, 10, 15), repeats: 25 })).toBeNull();
  });
});

describe("duration", () => {
  it("has the unit that keeps the number short", () => {
    expect([12.34, 456.7, 1_770, 36_905].map(duration)).toEqual(["12.3 µs", "457 µs", "1.77 ms", "36.9 ms"]);
  });
});

describe("the numbers of a query", () => {
  const FAST: SearchResponse = {
    ...HNSW,
    timing_us: { exact: { median: 480, min: 400, max: 900 }, approx: { median: 120, min: 100, max: 300 }, repeats: 25 },
  };
  const of = (result: SearchResponse) => queryMetrics(result.k, result.approx_index, result);
  const strip = (result: SearchResponse | undefined, more: Partial<Parameters<typeof MetricStrip>[0]> = {}) =>
    renderToStaticMarkup(
      <MetricStrip
        k={3}
        approx="hnsw"
        result={result}
        source="Your question"
        searching={false}
        drawing={false}
        details={false}
        onDetails={() => {}}
        {...more}
      />,
    );

  it("are the measured ones, each with what it stands on", () => {
    expect(of(FAST)).toEqual([
      { label: "Recall@3", value: "66.7%", detail: "2 of 3 true neighbors" },
      { label: "Latency", value: "120 µs", detail: "median; the repeats took 100 µs – 300 µs", timed: true },
      { label: "Speedup", value: "4.0×", detail: "exact search: 480 µs", timed: true },
    ]);
  });

  it("round no recall up to 100%", () => {
    const recall = (value: number) => queryMetrics(200, "hnsw", { ...FAST, k: 200, recall: value })[0]?.value;
    expect([1, 0.995, 0.9, 0].map(recall)).toEqual(["100%", "99.5%", "90%", "0%"]);
  });

  it("claim no speedup without a clear one, and say so next to it", () => {
    expect(of(HNSW)[2]).toEqual({
      label: "Speedup",
      value: "–",
      detail: "The times of both searches overlap.",
      caveat: "no measurable difference",
      timed: true,
    });
    expect(text(strip(HNSW))).toContain("Speedup no measurable difference –");
  });

  it("count the scanned vectors for IVF only: FAISS does not count them for HNSW here", () => {
    expect(of(IVF)[3]).toEqual({ label: "Scanned", value: "80%", detail: "4 of 5 vectors" });
    expect(of(FAST)).toHaveLength(3);
  });

  it("have their places before the first result, and no value", () => {
    expect(queryMetrics(10, "ivf").map((m) => [m.label, m.value])).toEqual([
      ["Recall@10", null],
      ["Latency", null],
      ["Speedup", null],
      ["Scanned", null],
    ]);
  });

  it("say which query they are for, and open its other numbers", () => {
    expect(strip(FAST)).toContain('aria-label="Numbers of this query"');
    expect(text(strip(FAST))).toContain("Your question Query details");
    expect(strip(FAST)).toMatch(/<button[^>]*aria-pressed="false"/);
    expect(strip(FAST, { details: true })).toMatch(/<button[^>]*aria-pressed="true"/);
    expect(strip(undefined, { onDetails: undefined })).not.toContain("<button");
  });

  it("wait as gray bars while the first search runs, and as dashes before it", () => {
    expect(strip(undefined, { searching: true }).match(/skeleton-line/g)).toHaveLength(3);
    expect(strip(undefined)).not.toContain("skeleton-line");
    expect(strip(FAST, { searching: true })).not.toContain("skeleton-line");
    expect(strip(FAST, { searching: true })).toContain('aria-busy="true"');
  });

  it("mark only the times as uncertain while the map is drawn", () => {
    const shown = strip(FAST, { drawing: true });
    expect(text(shown).match(/while the map was drawn/g)).toHaveLength(2);
    expect(text(shown)).toContain("Recall@3 66.7%");
    expect(strip(FAST)).not.toContain("while the map was drawn");
  });
});
