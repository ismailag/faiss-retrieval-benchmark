import { Suspense, lazy, useCallback, useState } from "react";
import { type ConfigResponse, type DatasetParams, type SearchRequest, api } from "../api";
import { useRequest } from "../useRequest";
import { Controls, type Dimension, type Params, paramsFrom } from "./Controls";
import { MetricsBar, NeighborTable } from "./Results";
import type { Toggle } from "./space/encoding";

// three.js loads with the vector space, the first time the playground draws it, so the
// Benchmarks tab alone does not carry it.
const VectorSpace = lazy(() => import("./space/VectorSpace"));

/** The legend has no toggles yet: nothing is hidden. */
const NOTHING_HIDDEN: ReadonlySet<Toggle> = new Set();

/** Where the query starts in each dimension, before the first click. */
const START_QUERY: Record<Dimension, number[]> = { 2: [0.25, -0.1], 3: [0.25, -0.1, 0.1] };

/** The approximate index part of a search request: HNSW or IVF, never both. */
function approxRequest(params: Params): Pick<SearchRequest, "hnsw" | "ivf"> {
  return params.approx === "ivf"
    ? { ivf: { nlist: params.nlist, nprobe: params.nprobe } }
    : { hnsw: { m: params.m, ef_construction: params.ef_construction, ef_search: params.ef_search } };
}

/** The approximate index's FAISS class and its parameters, for the vector space's title. */
function approxLabel(params: Params): { index: string; detail: string } {
  return params.approx === "ivf"
    ? { index: "IndexIVFFlat", detail: `nlist ${params.nlist} · nprobe ${params.nprobe}` }
    : {
        index: "IndexHNSWFlat",
        detail: `M ${params.m} · efConstruction ${params.ef_construction} · efSearch ${params.ef_search}`,
      };
}

function approxNote(params: Params): string {
  if (params.approx === "hnsw") return "Walks a proximity graph; compared against the exact result.";
  return "Scans the points of the nprobe cells nearest to the query (brighter points, filled squares); compared against the exact result.";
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

  const pick = useCallback(
    (q: number[]) => setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q })),
    [],
  );

  // Points of the other dimension are still shown for a moment after a switch; wait for these.
  const shown = points.data && points.data.points[0]?.length === params.dim ? points.data : undefined;
  const error = points.error ?? search.error;

  return (
    <div className="playground">
      <Controls
        params={params}
        limits={config.limits}
        minPointsPerCell={config.min_points_per_cell}
        dimensions={config.dimensions}
        onChange={setParams}
      />
      <section className="stack">
        {error && <div className="banner">Request failed: {error}</div>}
        {result && <MetricsBar result={result} loading={search.loading || points.loading} />}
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
              hidden={NOTHING_HIDDEN}
              onQuery={pick}
            />
          </Suspense>
        )}
        <p className="note" style={{ margin: 0 }}>
          Educational {params.dim}-D view, Euclidean distance. Both views show the same{" "}
          {params.n_points.toLocaleString()} points and the same query. {approxNote(params)}
        </p>
        {result && <NeighborTable result={result} />}
      </section>
    </div>
  );
}
