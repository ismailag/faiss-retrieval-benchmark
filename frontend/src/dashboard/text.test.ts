import { describe, expect, it } from "vitest";
import type { BenchmarkResult, IndexResult, Measured, SearchCase } from "../api";
import { buildDetail, emptyResults, footer, plain, ranged, setting } from "./text";

const measured = (median: number, min = median, max = median): Measured => ({
  median,
  min,
  max,
  values: [min, median, max],
});

function searchCase(changes: Partial<SearchCase>): SearchCase {
  const latency = measured(10);
  return {
    ef_search: null,
    nprobe: null,
    recall_at_k: measured(1),
    missing_ids: measured(0),
    latency_us: { mean: latency, p50: latency, p95: latency, p99: latency },
    qps: measured(1_000),
    distance_computations_per_query: null,
    ...changes,
  };
}

function index(label: string, searches: SearchCase[], train: Measured | null = null): IndexResult {
  const kind = label.startsWith("IVF") ? "ivf" : label.startsWith("HNSW") ? "hnsw" : "flat";
  return {
    label,
    kind,
    hnsw: kind === "hnsw" ? { m: 16, ef_construction: 40 } : null,
    ivf: kind === "ivf" ? { nlist: 64 } : null,
    train_seconds: train,
    add_seconds: measured(0.25, 0.2, 0.3),
    build_seconds: measured(0.25),
    size_bytes: measured(1e6),
    searches,
  };
}

const flat = index("Flat (exact)", [searchCase({})]);
const hnsw = index("HNSW M=16 efC=40", [searchCase({ ef_search: 32 })]);
const ivf = index(
  "IVF nlist=64",
  [searchCase({ nprobe: 1, missing_ids: measured(4, 3, 6) }), searchCase({ nprobe: 16 })],
  measured(1.5, 1.25, 2),
);

// Only the fields the text helpers read; the rest of a result does not matter to them.
const result = {
  config: { k: 10, runs: 5 },
  dataset: { description: "Synthetic clusters", n_base: 5_000, dim: 32, n_queries: 200 },
  environment: { cpu_model: "Test CPU", latency_threads: 1 },
  indexes: [flat, hnsw, ivf],
} as unknown as BenchmarkResult;

describe("dashboard text", () => {
  it("names the search setting of each index family", () => {
    expect([flat, hnsw, ivf].flatMap((i) => i.searches.slice(0, 1).map(setting))).toEqual([
      "–",
      "efSearch 32",
      "nprobe 1",
    ]);
  });

  it("formats numbers by size and ranges as median (min–max)", () => {
    expect([plain(1234.5), plain(12.34), plain(0.12345)]).toEqual(["1,235", "12.3", "0.123"]);
    expect(ranged(measured(0.25, 0.2, 0.3))).toBe("0.250 (0.200–0.300)");
  });

  it("states training time only for indexes that train", () => {
    expect(buildDetail(hnsw)).toBe("no training; adding 0.250 s (0.200 s–0.300 s)");
    expect(buildDetail(ivf)).toBe(
      "training 1.5 s (1.3 s–2.0 s) + adding 0.250 s (0.200 s–0.300 s)",
    );
  });

  it("lists only the cases that left result slots empty", () => {
    expect(emptyResults(result)).toEqual(["IVF nlist=64 at nprobe 1 left 4 of 2,000 result slots empty (3–6)"]);
  });

  it("describes the dataset, hardware and runs under each chart", () => {
    expect(footer(result)).toBe(
      "Synthetic clusters: 5,000 × 32-d vectors, 200 queries, k=10 · Test CPU, latency on 1 thread · " +
        "median of 5 runs, bars = min–max",
    );
  });
});
