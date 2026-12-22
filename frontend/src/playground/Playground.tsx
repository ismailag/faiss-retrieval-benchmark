import { Suspense, lazy, useCallback, useState } from "react";
import { type ConfigResponse, type DatasetParams, type SearchRequest, api } from "../api";
import { useRequest } from "../useRequest";
import { Controls, type Dimension, type Params, paramsFrom } from "./Controls";
import { MetricsBar, NeighborTable } from "./Results";
import { Legend } from "./space/Legend";
import type { Toggle } from "./space/encoding";

// three.js loads with the vector space, the first time the playground draws it, so the
// Benchmarks tab alone does not carry it.
const VectorSpace = lazy(() => import("./space/VectorSpace"));

/** Where the query starts in each dimension, before the first click. */
const START_QUERY: Record<Dimension, number[]> = { 2: [0.25, -0.1], 3: [0.25, -0.1, 0.1] };

/** The approximate index part of a search request: HNSW or IVF, never both. */
export function approxRequest(params: Params): Pick<SearchRequest, "hnsw" | "ivf"> {
  return params.approx === "ivf"
    ? { ivf: { nlist: params.nlist, nprobe: params.nprobe } }
    : { hnsw: { m: params.m, ef_construction: params.ef_construction, ef_search: params.ef_search } };
}

/** The approximate index's FAISS class and its parameters, for the vector space's title. */
export function approxLabel(params: Params): { index: string; detail: string } {
  return params.approx === "ivf"
    ? { index: "IndexIVFFlat", detail: `nlist ${params.nlist} · nprobe ${params.nprobe}` }
    : {
        index: "IndexHNSWFlat",
        detail: `M ${params.m} · efConstruction ${params.ef_construction} · efSearch ${params.ef_search}`,
      };
}

/** How the approximate index searches, in one sentence for the legend. */
export function method(params: Params): string {
  return params.approx === "hnsw"
    ? `HNSW walks a proximity graph from an entry point and keeps the efSearch best candidates, so it can stop before it reaches a true neighbor.`
    : `IVF compares the query only with the points in the ${params.nprobe === 1 ? "cell whose center is" : `${params.nprobe} cells whose centers are`} nearest to it (brighter points, filled squares).`;
}

export function Playground({ config }: { config: ConfigResponse }) {
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  // One query per dimension, so switching back keeps the last query of that view.
  const [queries, setQueries] = useState(START_QUERY);
  const query = queries[params.dim];

  const dataset: DatasetParams = {
    dim: params.dim,
    seed: params.seed,
    n_points: params.n_points,
    n_clusters: params.n_clusters,
    spread: params.spread,
  };
  const datasetKey = JSON.stringify(dataset);
  const points = useRequest(datasetKey, (signal) => api.points(dataset, signal), 200);

  const searchBody: SearchRequest = { dataset, query, k: params.k, ...approxRequest(params) };
  const searchKey = `${datasetKey}|${JSON.stringify({ ...searchBody, dataset: undefined })}`;
  const search = useRequest(searchKey, (signal) => api.search(searchBody, signal), 120);
  // Draw a search result only on the points it was computed for (the key includes the
  // dimension), and only for the index the right panel names.
  const result =
    points.dataKey !== undefined &&
    search.dataKey?.startsWith(`${points.dataKey}|`) &&
    search.data?.approx_index === params.approx
      ? search.data
      : undefined;

  // Result classes the legend hides, and whether both views share one camera: kept across a
  // dimension switch, which mounts a new vector space.
  const [hidden, setHidden] = useState<ReadonlySet<Toggle>>(() => new Set());
  const toggle = useCallback(
    (t: Toggle) =>
      setHidden((all) => {
        const next = new Set(all);
        if (!next.delete(t)) next.add(t);
        return next;
      }),
    [],
  );
  const [sync, setSync] = useState(true);

  const pick = useCallback(
    (q: number[]) => setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q })),
    [],
  );

  // Points of the other dimension are still shown for a moment after a switch; wait for these.
  const shown = points.data && points.data.points[0]?.length === params.dim ? points.data : undefined;
  const error = points.error ?? search.error;

  return (
    <div className="playground">
      {error && <div className="banner">Request failed: {error}</div>}
      {shown && (
        <Suspense fallback={<p className="note">Loading the vector space…</p>}>
          <VectorSpace
            key={params.dim}
            dim={params.dim}
            points={shown}
            result={result}
            pending={search.dataKey !== searchKey}
            query={query}
            approx={approxLabel(params)}
            hidden={hidden}
            sync={sync}
            onSync={setSync}
            onQuery={pick}
            footer={
              <Legend
                dim={params.dim}
                result={result}
                approx={params.approx}
                hidden={hidden}
                onToggle={toggle}
                method={method(params)}
              />
            }
          />
        </Suspense>
      )}
      <Controls
        params={params}
        limits={config.limits}
        minPointsPerCell={config.min_points_per_cell}
        dimensions={config.dimensions}
        onChange={setParams}
      />
      {result && <MetricsBar result={result} loading={search.loading || points.loading} />}
      {result && <NeighborTable result={result} />}
    </div>
  );
}
