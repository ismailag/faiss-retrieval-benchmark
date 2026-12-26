import type { QuestionModel, SearchResponse } from "../api";

const micro = (v: number) => (v < 100 ? v.toFixed(1) : v.toFixed(0));

export const INDEX = {
  hnsw: { name: "HNSW", faiss: "IndexHNSWFlat" },
  ivf: { name: "IVF", faiss: "IndexIVFFlat" },
} as const;

const EXACT_INDEX = { l2: "IndexFlatL2", cosine: "IndexFlatIP" } as const;

/** A search time with the unit that keeps the number short. */
export function duration(us: number): string {
  if (us < 1_000) return `${micro(us)} µs`;
  return `${(us / 1_000).toFixed(us < 10_000 ? 2 : 1)} ms`;
}

/**
 * How many times faster the approximate search was, by the medians; null without a clear
 * difference. It is clear when the usual time of one search lies outside every repeat of the other.
 * The gap is not compared with the full range, as in the benchmarks: with 25 short repeats, one
 * interruption by the system makes that range many times longer than the search.
 */
export function speedup({ exact, approx }: SearchResponse["timing_us"]): number | null {
  const clear = approx.median < exact.min || exact.median < approx.min;
  return clear ? exact.median / approx.median : null;
}

/** One number of a query, and what it stands on; no value before the first result. */
export interface QueryMetric {
  label: string;
  value: string | null;
  detail: string;
  /** What the reader must know with the number, next to its name. */
  caveat?: string;
  /** A time: other work on the computer changes it. */
  timed?: true;
}

/** A share in percent; less than all of it is never rounded up to 100%. */
function percent(share: number): string {
  const value = Math.min(Math.round(share * 1_000) / 10, share < 1 ? 99.9 : 100);
  return `${value.toFixed(Number.isInteger(value) ? 0 : 1)}%`;
}

/** The numbers of one query. Only what was measured: FAISS counts the scanned vectors for IVF here. */
export function queryMetrics(k: number, approx: "hnsw" | "ivf", result?: SearchResponse): QueryMetric[] {
  const labels = [`Recall@${result?.k ?? k}`, "Latency", "Speedup"];
  if (!result) {
    return [...labels, ...(approx === "ivf" ? ["Scanned"] : [])].map((label) => ({ label, value: null, detail: "" }));
  }
  const times = result.timing_us;
  const factor = speedup(times);
  const [recall = "", latency = "", faster = ""] = labels;
  const metrics: QueryMetric[] = [
    { label: recall, value: percent(result.recall), detail: `${result.matched_ids.length} of ${result.k} true neighbors` },
    {
      label: latency,
      value: duration(times.approx.median),
      detail: `median; the repeats took ${duration(times.approx.min)} – ${duration(times.approx.max)}`,
      timed: true,
    },
    factor === null
      ? {
          label: faster,
          value: "–",
          detail: "The times of both searches overlap.",
          caveat: "no measurable difference",
          timed: true,
        }
      : {
          label: faster,
          value: `${factor.toFixed(factor < 10 ? 1 : 0)}×`,
          detail: `exact search: ${duration(times.exact.median)}`,
          timed: true,
        },
  ];
  if (result.ivf) {
    const { points_compared: scanned } = result.ivf;
    const total = result.n_searched;
    metrics.push({
      label: "Scanned",
      value: percent(scanned / total),
      detail: `${scanned.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} vectors`,
    });
  }
  return metrics;
}

/** The main numbers of the query on screen, in one row of a fixed height. */
export function MetricStrip({
  k,
  approx,
  result,
  source,
  searching,
  drawing,
  details,
  onDetails,
}: {
  k: number;
  approx: "hnsw" | "ivf";
  /** Missing before the first answer. */
  result: SearchResponse | undefined;
  /** What the query is: a question, a spot on the map. */
  source: string;
  searching: boolean;
  /** The server drew the map while it measured, on several threads: the times are longer than usual. */
  drawing: boolean;
  /** The page shows every number of the query in place of the map. */
  details: boolean;
  /** Missing before the first search. */
  onDetails?: (open: boolean) => void;
}) {
  return (
    <section className="strip" aria-label="Numbers of this query" aria-busy={searching}>
      <dl>
        {queryMetrics(k, approx, result).map(({ label, value, detail, caveat, timed }) => {
          const says = timed && drawing && value !== null ? "while the map was drawn" : caveat;
          return (
            <div key={label} title={[detail, says].filter(Boolean).join(" · ") || undefined}>
              <dt>
                {label}
                {says && <small>{says}</small>}
              </dt>
              <dd>{value ?? (searching ? <span className="skeleton-line" /> : "–")}</dd>
            </div>
          );
        })}
      </dl>
      {onDetails && (
        <div className="strip-source">
          <span>{source}</span>
          <button type="button" className="button" aria-pressed={details} onClick={() => onDetails(!details)}>
            Query details
          </button>
        </div>
      )}
    </section>
  );
}

export function MetricsBar({
  result,
  loading,
  model = null,
}: {
  result: SearchResponse;
  loading: boolean;
  /** What embeds the questions; null when the data takes none. */
  model?: QuestionModel | null;
}) {
  const { exact, approx, repeats } = result.timing_us;
  const cosine = result.metric === "cosine";
  const index = INDEX[result.approx_index];
  const cells = result.ivf;
  return (
    <div className="card metrics" aria-busy={loading}>
      <div className="metric">
        <div className="label">Recall@{result.k}</div>
        <div className="value">{result.recall.toFixed(2)}</div>
      </div>
      <div className="metric">
        <div className="label">
          <span className="status correct">correct</span>
        </div>
        <div className="value">{result.matched_ids.length}</div>
      </div>
      <div className="metric">
        <div className="label">
          <span className="status missed">missed</span>
        </div>
        <div className="value">{result.missed_ids.length}</div>
      </div>
      <div className="metric">
        <div className="label">
          <span className="status approx-only">approx-only</span>
        </div>
        <div className="value">{result.incorrect_ids.length}</div>
      </div>
      {result.empty_slots > 0 && (
        <div className="metric">
          <div className="label">
            <span className="status empty">empty slots</span>
          </div>
          <div className="value">{result.empty_slots}</div>
        </div>
      )}
      {cells && (
        <div className="metric">
          <div className="label">IVF distances computed</div>
          <div className="value">{cells.points_compared.toLocaleString("en-US")}</div>
          <div className="range">
            exact search: {result.n_searched.toLocaleString("en-US")}
          </div>
        </div>
      )}
      <div className="metric">
        <div className="label">Exact search ({EXACT_INDEX[result.metric]})</div>
        <div className="value">{micro(exact.median)} µs</div>
        <div className="range">
          {micro(exact.min)}–{micro(exact.max)} µs
        </div>
      </div>
      <div className="metric">
        <div className="label">
          {index.name} search ({index.faiss})
        </div>
        <div className="value">{micro(approx.median)} µs</div>
        <div className="range">
          {micro(approx.min)}–{micro(approx.max)} µs
        </div>
      </div>
      {result.embed_ms !== null && model && (
        <div className="metric">
          <div className="label">Question to vector ({model.host === null ? "BGE-M3" : model.name})</div>
          <div className="value">{result.embed_ms.toFixed(1)} ms</div>
          <div className="range">measured once{model.host !== null && ", with the network"}</div>
        </div>
      )}
      <p className="note">
        Recall: the share of the true nearest neighbors, found by exact search, that {index.name} returned. Latency: one
        query on the server, median and min–max of {repeats} alternating repeats, without the time to turn a question into
        a vector. Speedup: exact median over approximate median, shown only when the usual time of one search lies outside
        every repeat of the other.
        {cosine
          ? ` Not a benchmark: one query over ${result.n_searched.toLocaleString("en-US")} vectors. The index advice measures many queries.`
          : " Not a benchmark: tiny 2-D and 3-D searches are dominated by call overhead. Measured numbers are under Benchmarks."}
        {cells &&
          ` IVF distances: every cell center (${cells.centroids.length}) plus every point in the ${cells.searched_cells.length} scanned cells.`}
        {result.empty_slots > 0 &&
          " Empty slots: the scanned cells held fewer than k points; each counts as a miss."}
      </p>
    </div>
  );
}

export function NeighborTable({ result }: { result: SearchResponse }) {
  const missed = new Set(result.missed_ids);
  const matched = new Set(result.matched_ids);
  const name = INDEX[result.approx_index].name;
  const score = result.metric === "cosine" ? "similarity" : "distance";
  return (
    <div className="card scroll">
      <h3>
        Top-{result.k}, nearest first (
        {result.metric === "cosine" ? "cosine similarity, higher is closer" : "Euclidean distance"})
      </h3>
      <table>
        <thead>
          <tr>
            <th>Rank</th>
            <th>Exact id</th>
            <th>Exact {score}</th>
            <th className="text">Found by {name}?</th>
            <th>{name} id</th>
            <th>
              {name} {score}
            </th>
            <th className="text">{name} result</th>
          </tr>
        </thead>
        <tbody>
          {result.exact.ids.map((id, i) => {
            const approxId = result.approx.ids[i];
            return (
              <tr key={i}>
                <td>{i + 1}</td>
                <td>{id}</td>
                <td>{result.exact.scores[i]?.toFixed(4)}</td>
                <td className="text">
                  {missed.has(id) ? (
                    <span className="status missed">missed</span>
                  ) : (
                    <span className="status correct">found</span>
                  )}
                </td>
                <td>{approxId ?? "–"}</td>
                <td>{result.approx.scores[i]?.toFixed(4) ?? "–"}</td>
                <td className="text">
                  {approxId === undefined ? (
                    <span className="status empty">empty</span>
                  ) : matched.has(approxId) ? (
                    <span className="status correct">correct</span>
                  ) : (
                    <span className="status approx-only">approx-only</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
