import type { BenchmarkResult, IndexResult, Measured, SearchCase } from "../api";

/** A number with as many digits as its size needs. */
export function plain(value: number): string {
  if (value >= 100) return Math.round(value).toLocaleString("en-US");
  if (value >= 1) return value.toFixed(1);
  return value.toFixed(3);
}

export const seconds = (v: number) => (v < 1 ? `${v.toFixed(3)} s` : `${v.toFixed(1)} s`);
export const count = (v: number) => Math.round(v).toLocaleString("en-US");

/** The median with the min–max range of the runs, as in the tables of docs/benchmarks.md. */
export function ranged(m: Measured, format: (v: number) => string = plain): string {
  return `${format(m.median)} (${format(m.min)}–${format(m.max)})`;
}

/** The search parameter of one case: "efSearch 64", "nprobe 8", or a dash for exact search. */
export function setting(c: SearchCase): string {
  if (c.ef_search !== null) return `efSearch ${c.ef_search}`;
  if (c.nprobe !== null) return `nprobe ${c.nprobe}`;
  return "–";
}

/** Training and adding time of one build; Flat and HNSW need no training. */
export function buildDetail(i: IndexResult): string {
  const adding = `adding ${ranged(i.add_seconds, seconds)}`;
  return i.train_seconds ? `training ${ranged(i.train_seconds, seconds)} + ${adding}` : `no training; ${adding}`;
}

/** One line per case that left result slots empty (IVF only), as in docs/benchmarks.md. */
export function emptyResults(result: BenchmarkResult): string[] {
  const slots = count(result.dataset.n_queries * result.config.k);
  return result.indexes.flatMap((index) =>
    index.searches
      .filter((c) => c.missing_ids.max > 0)
      .map(
        (c) =>
          `${index.label} at ${setting(c)} left ${count(c.missing_ids.median)} of ${slots} result slots empty ` +
          `(${count(c.missing_ids.min)}–${count(c.missing_ids.max)})`,
      ),
  );
}

/** The dataset, hardware and run count under each chart. */
export function footer(result: BenchmarkResult): string {
  const d = result.dataset;
  const e = result.environment;
  return (
    `${d.description}: ${d.n_base.toLocaleString("en-US")} × ${d.dim}-d vectors, ${d.n_queries.toLocaleString("en-US")} queries, ` +
    `k=${result.config.k} · ${e.cpu_model}, latency on ${e.latency_threads} thread · ` +
    `median of ${result.config.runs} runs, bars = min–max`
  );
}
