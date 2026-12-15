import type { SearchResponse } from "../api";

const micro = (v: number) => (v < 100 ? v.toFixed(1) : v.toFixed(0));

export function MetricsBar({ result, loading }: { result: SearchResponse; loading: boolean }) {
  const { exact, approx, repeats } = result.timing_us;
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
          <span className="status incorrect">incorrect</span>
        </div>
        <div className="value">{result.incorrect_ids.length}</div>
      </div>
      <div className="metric">
        <div className="label">Exact search (IndexFlatL2)</div>
        <div className="value">{micro(exact.median)} µs</div>
        <div className="range">
          {micro(exact.min)}–{micro(exact.max)} µs
        </div>
      </div>
      <div className="metric">
        <div className="label">HNSW search (IndexHNSWFlat)</div>
        <div className="value">{micro(approx.median)} µs</div>
        <div className="range">
          {micro(approx.min)}–{micro(approx.max)} µs
        </div>
      </div>
      <p className="note" style={{ flexBasis: "100%", margin: 0 }}>
        Latency: one query on the server, median and min–max of {repeats} alternating repeats.
        Not a benchmark: tiny 2-D searches are dominated by call overhead. Measured numbers are in
        the Benchmarks tab.
      </p>
    </div>
  );
}

export function NeighborTable({ result }: { result: SearchResponse }) {
  const missed = new Set(result.missed_ids);
  const matched = new Set(result.matched_ids);
  return (
    <div className="card scroll">
      <h3>Top-{result.k}, nearest first (Euclidean distance)</h3>
      <table>
        <thead>
          <tr>
            <th>Rank</th>
            <th>Exact id</th>
            <th>Exact distance</th>
            <th className="text">Found by HNSW?</th>
            <th>HNSW id</th>
            <th>HNSW distance</th>
            <th className="text">HNSW result</th>
          </tr>
        </thead>
        <tbody>
          {result.exact.ids.map((id, i) => {
            const approxId = result.approx.ids[i];
            return (
              <tr key={i}>
                <td>{i + 1}</td>
                <td>{id}</td>
                <td>{result.exact.distances[i]?.toFixed(4)}</td>
                <td className="text">
                  {missed.has(id) ? (
                    <span className="status missed">missed</span>
                  ) : (
                    <span className="status correct">found</span>
                  )}
                </td>
                <td>{approxId}</td>
                <td>{result.approx.distances[i]?.toFixed(4)}</td>
                <td className="text">
                  {approxId !== undefined && matched.has(approxId) ? (
                    <span className="status correct">correct</span>
                  ) : (
                    <span className="status incorrect">incorrect</span>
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
