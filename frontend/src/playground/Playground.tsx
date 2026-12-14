import { useCallback, useMemo, useState } from "react";
import { type ConfigResponse, type DatasetParams, api } from "../api";
import { usePalette } from "../theme";
import { useRequest } from "../useRequest";
import { Controls, type Params, paramsFrom } from "./Controls";
import { NeighborPlot, squareExtent } from "./NeighborPlot";
import { MetricsBar, NeighborTable } from "./Results";

export function Playground({ config }: { config: ConfigResponse }) {
  const palette = usePalette();
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  const [query, setQuery] = useState<[number, number]>([0.25, -0.1]);

  const dataset: DatasetParams = {
    seed: params.seed,
    n_points: params.n_points,
    n_clusters: params.n_clusters,
    spread: params.spread,
  };
  const datasetKey = JSON.stringify(dataset);
  const points = useRequest(datasetKey, (signal) => api.points(dataset, signal), 200);

  const searchBody = {
    dataset,
    query,
    k: params.k,
    hnsw: { m: params.m, ef_construction: params.ef_construction, ef_search: params.ef_search },
  };
  const search = useRequest(
    `${datasetKey}|${JSON.stringify({ ...searchBody, dataset: undefined })}`,
    (signal) => api.search(searchBody, signal),
    120,
  );
  // Draw a search result only on the points it was computed for.
  const result =
    points.dataKey !== undefined && search.dataKey?.startsWith(`${points.dataKey}|`)
      ? search.data
      : undefined;

  const extent = useMemo(
    () => (points.data ? squareExtent(points.data.points) : { min: -1, max: 1 }),
    [points.data],
  );
  const pick = useCallback((q: [number, number]) => setQuery(q), []);
  const error = points.error ?? search.error;

  return (
    <div className="playground">
      <Controls params={params} limits={config.limits} onChange={setParams} />
      <section className="stack">
        {error && <div className="banner">Request failed: {error}</div>}
        {result && <MetricsBar result={result} loading={search.loading || points.loading} />}
        <p className="note" style={{ margin: 0 }}>
          Educational 2-D view, Euclidean distance. Click anywhere in either plot to search from
          that point. Both panels show the same {params.n_points.toLocaleString()} points and the
          same query.
        </p>
        {points.data && (
          <div className="panels">
            <div className="card">
              <h2>Exact search · IndexFlatL2</h2>
              <p className="note" style={{ margin: 0 }}>
                Compares the query with every point: the true top-{params.k}.
              </p>
              <NeighborPlot
                mode="exact"
                points={points.data}
                result={result}
                extent={extent}
                palette={palette}
                onPick={pick}
              />
            </div>
            <div className="card">
              <h2>
                Approximate search · IndexHNSWFlat (M {params.m}, efConstruction{" "}
                {params.ef_construction}, efSearch {params.ef_search})
              </h2>
              <p className="note" style={{ margin: 0 }}>
                Walks a proximity graph; compared against the exact result.
              </p>
              <NeighborPlot
                mode="approx"
                points={points.data}
                result={result}
                extent={extent}
                palette={palette}
                onPick={pick}
              />
            </div>
          </div>
        )}
        {result && <NeighborTable result={result} />}
      </section>
    </div>
  );
}
