import { useState } from "react";
import { type BenchmarkResult, type Measured, type SearchCase, api } from "../api";
import { usePalette } from "../theme";
import { useRequest } from "../useRequest";
import { BarsChart, TradeoffChart, plain, setting } from "./charts";

const LATENCY = {
  p50: (c: SearchCase) => c.latency_us.p50,
  p95: (c: SearchCase) => c.latency_us.p95,
  p99: (c: SearchCase) => c.latency_us.p99,
  mean: (c: SearchCase) => c.latency_us.mean,
} as const;
type LatencyKey = keyof typeof LATENCY;

const qps = (c: SearchCase) => c.qps;
const buildSeconds = (i: BenchmarkResult["indexes"][number]) => i.build_seconds;
const sizeBytes = (i: BenchmarkResult["indexes"][number]) => i.size_bytes;
const seconds = (v: number) => (v < 1 ? `${v.toFixed(3)} s` : `${v.toFixed(1)} s`);
const megabytes = (v: number) => v.toFixed(1);
const recall = (v: number) => v.toFixed(3);
const count = (v: number) => Math.round(v).toLocaleString("en-US");

function ranged(m: Measured, format: (v: number) => string = plain): string {
  return `${format(m.median)} (${format(m.min)}–${format(m.max)})`;
}

function buildDetail(i: BenchmarkResult["indexes"][number]): string {
  const adding = `adding ${ranged(i.add_seconds, seconds)}`;
  return i.train_seconds ? `training ${ranged(i.train_seconds, seconds)} + ${adding}` : `no training; ${adding}`;
}

/** One line per case that left result slots empty (IVF only), as in the README. */
function emptyResults(result: BenchmarkResult): string[] {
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

function footer(result: BenchmarkResult): string {
  const d = result.dataset;
  const e = result.environment;
  return (
    `${d.description}: ${d.n_base.toLocaleString("en-US")} × ${d.dim}-d vectors, ${d.n_queries.toLocaleString("en-US")} queries, ` +
    `k=${result.config.k} · ${e.cpu_model}, latency on ${e.latency_threads} thread · ` +
    `median of ${result.config.runs} runs, bars = min–max`
  );
}

/** The published results, one per dataset, with a picker; the first available one is shown. */
export function Dashboard() {
  const [chosen, setChosen] = useState<string>();
  const list = useRequest("benchmarks", () => api.benchmarks(), 0);
  if (list.error) {
    return <div className="banner">Could not load the benchmark list: {list.error}</div>;
  }
  if (!list.data) return <p className="note">Loading the benchmark results…</p>;
  const name = chosen ?? list.data.find((b) => b.status === "ok")?.name;
  return (
    <div className="stack">
      <div className="toolbar" role="tablist" aria-label="Benchmark dataset">
        {list.data.map((b) => (
          <button
            key={b.name}
            type="button"
            role="tab"
            aria-selected={b.name === name}
            disabled={b.status !== "ok"}
            title={b.status === "ok" ? undefined : `No valid result for ${b.name} (${b.status})`}
            onClick={() => setChosen(b.name)}
          >
            {b.dataset ?? `${b.name} · ${b.status}`}
          </button>
        ))}
      </div>
      {name ? (
        <Published key={name} name={name} />
      ) : (
        <div className="banner">
          No published benchmark result yet. Run <code>uv run vecbench bench --published --report</code>.
        </div>
      )}
    </div>
  );
}

function Published({ name }: { name: string }) {
  const state = useRequest(name, (signal) => api.benchmark(name, signal), 0);
  if (state.error) {
    return <div className="banner">Could not load the benchmark result: {state.error}</div>;
  }
  if (!state.data) return <p className="note">Loading the benchmark result…</p>;
  return <Loaded result={state.data} />;
}

function Loaded({ result }: { result: BenchmarkResult }) {
  const palette = usePalette();
  const [latency, setLatency] = useState<LatencyKey>("p50");
  const env = result.environment;
  const d = result.dataset;
  const note = <p className="note">{footer(result)}</p>;
  const empty = emptyResults(result);

  return (
    <div className="dashboard">
      <div className="card wide">
        <h2>Measured benchmark · {d.dim}-d · cosine similarity</h2>
        <p className="note" style={{ margin: 0 }}>
          These numbers come from <code>uv run vecbench bench --published --report</code> (preset{" "}
          <code>{result.config.preset}</code>),
          not from the 2-D playground. {result.definitions.recall_at_k}
        </p>
        <dl className="setup">
          <dt>Data</dt>
          <dd>
            {d.description}: {d.n_base.toLocaleString("en-US")} vectors × {d.dim}-d,{" "}
            {d.n_queries.toLocaleString("en-US")} queries, k={result.config.k}
            {d.stored_n_base != null &&
              d.n_base < d.stored_n_base &&
              `; the base vectors are a seeded random sample of the ${d.stored_n_base.toLocaleString("en-US")} stored`}
            {d.stored_n_queries != null &&
              d.n_queries < d.stored_n_queries &&
              `; the queries are a seeded random sample of the ${d.stored_n_queries.toLocaleString("en-US")} stored`}
          </dd>
          {(d.url || d.license || d.sha256) && (
            <>
              <dt>Source</dt>
              <dd>
                {[d.url, d.license && `license ${d.license}`].filter(Boolean).join("; ")}
                {d.sha256 && (
                  <>
                    {d.url || d.license ? "; " : ""}stored data SHA-256 <code>{d.sha256.slice(0, 12)}</code>
                  </>
                )}
              </dd>
            </>
          )}
          <dt>Hardware</dt>
          <dd>
            {env.cpu_model}, {env.logical_cpus} logical CPUs, {env.os}
          </dd>
          <dt>Software</dt>
          <dd>
            Python {env.python}, FAISS {env.faiss}, NumPy {env.numpy}
          </dd>
          <dt>Threads</dt>
          <dd>
            build {env.build_threads}, batch search {env.search_threads}, latency{" "}
            {env.latency_threads}; {env.cache} cache
          </dd>
          <dt>Runs</dt>
          <dd>
            {result.config.runs} per case, alternating order; commit{" "}
            <code>{env.git_commit?.slice(0, 7) ?? "unknown"}</code>, finished{" "}
            {env.finished_at.slice(0, 16).replace("T", " ")} UTC
          </dd>
        </dl>
      </div>

      <div className="card wide">
        <div className="card-head">
          <h3>Recall against single-query latency</h3>
          <div className="segmented" role="group" aria-label="latency statistic">
            {(Object.keys(LATENCY) as LatencyKey[]).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={latency === key}
                onClick={() => setLatency(key)}
              >
                {key}
              </button>
            ))}
          </div>
        </div>
        <TradeoffChart
          result={result}
          palette={palette}
          metric={LATENCY[latency]}
          xName={`${latency} latency per query (µs, log scale)`}
          format={plain}
        />
        {note}
      </div>

      <div className="card wide">
        <h3>Recall against throughput</h3>
        <TradeoffChart
          result={result}
          palette={palette}
          metric={qps}
          xName="queries per second, one batch call, 1 thread (log scale)"
          format={plain}
        />
        {note}
      </div>

      <div className="card">
        <h3>Build time</h3>
        <BarsChart
          result={result}
          palette={palette}
          value={buildSeconds}
          scale={1}
          xName="training + adding wall time (s)"
          format={seconds}
          detail={buildDetail}
        />
        {note}
      </div>

      <div className="card">
        <h3>Index size</h3>
        <BarsChart
          result={result}
          palette={palette}
          value={sizeBytes}
          scale={1e6}
          xName="serialized index (MB = 10⁶ bytes)"
          format={megabytes}
          reference={{
            value: result.raw_vector_bytes / 1e6,
            label: `raw vectors ${megabytes(result.raw_vector_bytes / 1e6)} MB`,
          }}
        />
        {note}
      </div>

      <div className="card wide scroll">
        <h3>All cases (median and min–max over runs)</h3>
        <table>
          <thead>
            <tr>
              <th>Index</th>
              <th>Search setting</th>
              <th>Recall@{result.config.k}</th>
              <th>p50 µs</th>
              <th>p95 µs</th>
              <th>p99 µs</th>
              <th>Mean µs</th>
              <th>QPS (batch)</th>
              <th>Distances / query</th>
            </tr>
          </thead>
          <tbody>
            {result.indexes.flatMap((index) =>
              index.searches.map((c) => (
                <tr key={`${index.label}-${setting(c)}`}>
                  <td>{index.label}</td>
                  <td>{setting(c)}</td>
                  <td>{ranged(c.recall_at_k, recall)}</td>
                  <td>{ranged(c.latency_us.p50)}</td>
                  <td>{ranged(c.latency_us.p95)}</td>
                  <td>{ranged(c.latency_us.p99)}</td>
                  <td>{ranged(c.latency_us.mean)}</td>
                  <td>{ranged(c.qps)}</td>
                  <td>
                    {c.distance_computations_per_query
                      ? ranged(c.distance_computations_per_query)
                      : `${d.n_base.toLocaleString("en-US")} (all)`}
                  </td>
                </tr>
              )),
            )}
          </tbody>
        </table>
        {empty.length > 0 && (
          <p className="note">
            Empty results: {empty.join("; ")}, median and min–max over runs. The probed lists held
            fewer than k vectors in total; every empty slot counts as a miss in recall.
          </p>
        )}
        {result.tied_queries > 0 && (
          <p className="note">
            Ties at rank {result.config.k}: for {count(result.tied_queries)} of {count(d.n_queries)} queries, the{" "}
            {result.config.k}th and {result.config.k + 1}th true neighbors have equal scores. An approximate
            search that returns the other one of the pair is counted as a miss. {result.definitions.tied_queries}
          </p>
        )}
      </div>
    </div>
  );
}
