import { Suspense, lazy, useCallback, useMemo, useState } from "react";
import {
  type ConfigResponse,
  type DatasetParams,
  type PointsResponse,
  type SearchRequest,
  type StoredPointsResponse,
  type StoredSearchRequest,
  type StoredViewParams,
  api,
} from "../api";
import { useRequest } from "../useRequest";
import { Controls, type Dimension, type Params, consistent, paramsFrom } from "./Controls";
import { MetricsBar, NeighborTable } from "./Results";
import { Legend } from "./space/Legend";
import { SpaceSkeleton } from "./space/SpaceSkeleton";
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

/** What the vector space's skeleton says while the first points of a dataset load. */
export function loadingMessage(stored: string | undefined): string {
  return stored
    ? `Drawing the UMAP map of ${stored}: a few seconds. The first map after UMAP is installed takes about a minute, while UMAP compiles its code.`
    : "Loading the points…";
}

/** The query marker nearest to a picked spot, by distance on the map. */
export function nearestQuery(markers: readonly (readonly number[])[], at: readonly number[]): number {
  let best = 0;
  let bestSquared = Number.POSITIVE_INFINITY;
  markers.forEach((marker, i) => {
    const squared = marker.reduce((sum, v, axis) => sum + (v - (at[axis] ?? 0)) ** 2, 0);
    if (squared < bestSquared) {
      best = i;
      bestSquared = squared;
    }
  });
  return best;
}

export function Playground({ config }: { config: ConfigResponse }) {
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  // One query per dimension, so switching back keeps the last query of that view.
  const [queries, setQueries] = useState(START_QUERY);

  // A stored dataset instead of synthetic clusters: searched in full dimension with cosine,
  // drawn on a PCA map, with one of its sampled queries as the query.
  const datasets = useRequest("datasets", () => api.datasets(), 0);
  const [source, setSource] = useState<string | null>(null);
  const stored = datasets.data?.find((d) => d.name === source);
  // A new object on every pick, so picking the marker of the current query again still moves
  // the drawn query back onto it.
  const [picked, setPicked] = useState({ index: 0 });
  const queryIndex = stored ? Math.min(picked.index, stored.n_queries - 1) : 0;

  const dataset: DatasetParams = {
    dim: params.dim,
    seed: params.seed,
    n_points: params.n_points,
    n_clusters: params.n_clusters,
    spread: params.spread,
  };
  const view: StoredViewParams = { dim: params.dim, seed: params.seed, n_points: params.n_points };
  const pointsKey = stored ? `stored:${stored.name}:${JSON.stringify(view)}` : JSON.stringify(dataset);
  const points = useRequest<PointsResponse | StoredPointsResponse>(
    pointsKey,
    (signal) => (stored ? api.storedPoints(stored.name, view, signal) : api.points(dataset, signal)),
    200,
  );

  // Points of the other dimension or source are still shown for a moment after a switch; wait
  // for these.
  const shown =
    points.data &&
    points.data.points[0]?.length === params.dim &&
    "query_points" in points.data === (stored !== undefined)
      ? points.data
      : undefined;
  const map = shown && "query_points" in shown ? shown : undefined;
  const storedQuery = useMemo(() => {
    const q = map?.query_points[queryIndex];
    return q ? [...q] : undefined;
  }, [map, queryIndex, picked]);
  const query = stored ? (storedQuery ?? []) : queries[params.dim];

  const approx = approxRequest(params);
  const syntheticBody: SearchRequest = { dataset, query: queries[params.dim], k: params.k, ...approx };
  const storedBody: StoredSearchRequest = { dataset: view, query_index: queryIndex, k: params.k, ...approx };
  const body = stored ? storedBody : syntheticBody;
  const searchKey = `${pointsKey}|${JSON.stringify({ ...body, dataset: undefined })}`;
  const search = useRequest(
    searchKey,
    (signal) =>
      stored ? api.storedSearch(stored.name, storedBody, signal) : api.search(syntheticBody, signal),
    120,
  );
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
    (q: number[]) => {
      if (map) setPicked({ index: nearestQuery(map.query_points, q) });
      else setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q }));
    },
    [map],
  );

  const choose = (name: string | null) => {
    setSource(name);
    setPicked({ index: 0 });
    const chosen = datasets.data?.find((d) => d.name === name);
    if (chosen) {
      setParams((p) => consistent({ ...p, n_points: Math.min(p.n_points, chosen.n_base) }, config.min_points_per_cell));
    }
  };

  const error = points.error ?? search.error ?? datasets.error;

  return (
    <div className="playground">
      {error && <div className="banner">Request failed: {error}</div>}
      {!shown && !error && <SpaceSkeleton message={loadingMessage(stored?.name)} />}
      {shown && (
        <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
          <VectorSpace
            key={`${source ?? ""}:${params.dim}`}
            dim={params.dim}
            points={shown}
            metric={map ? "cosine" : "l2"}
            redrawing={
              map && points.dataKey !== pointsKey && !points.error && stored
                ? `Drawing the new UMAP map of ${stored.name}…`
                : undefined
            }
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
                map={map && { datasetDim: map.dataset_dim, neighborsKept: map.neighbors_kept }}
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
        datasets={datasets.data ?? []}
        source={stored ? stored.name : null}
        onSource={choose}
      />
      {result && <MetricsBar result={result} loading={search.loading || points.loading} />}
      {result && <NeighborTable result={result} />}
    </div>
  );
}
