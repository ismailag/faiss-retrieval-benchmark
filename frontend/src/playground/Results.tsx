import type { QuestionModel, SearchResponse } from "../api";

const micro = (v: number) => (v < 100 ? v.toFixed(1) : v.toFixed(0));

export const INDEX = {
  hnsw: { name: "HNSW", faiss: "IndexHNSWFlat" },
  ivf: { name: "IVF", faiss: "IndexIVFFlat" },
} as const;

const EXACT_INDEX = { l2: "IndexFlatL2", cosine: "IndexFlatIP" } as const;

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
    <div className="card metrics" style={{ opacity: loading ? 0.6 : 1 }}>
      <div className="metric hero">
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
      <p className="note" style={{ flexBasis: "100%", margin: 0 }}>
        Latency: one query on the server, median and min–max of {repeats} alternating repeats.
        {cosine
          ? ` Not a benchmark: one query over ${result.n_searched.toLocaleString("en-US")} vectors. Measured numbers are in the Benchmarks tab.`
          : " Not a benchmark: tiny 2-D and 3-D searches are dominated by call overhead. Measured numbers are in the Benchmarks tab."}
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
