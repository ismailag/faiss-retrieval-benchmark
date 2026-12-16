import { Suspense, lazy, useCallback, useMemo, useState } from "react";
import { type ConfigResponse, type DatasetParams, type SearchRequest, api } from "../api";
import { palette } from "../theme";
import { useRequest } from "../useRequest";
import { Controls, type Dimension, type Params, paramsFrom } from "./Controls";
import { NeighborPlot, type View, squareExtent, toPoint, viewAround } from "./NeighborPlot";
import { MetricsBar, NeighborTable } from "./Results";
import type { Toggle } from "./space/encoding";

// three.js loads with the 3-D view, the first time it is shown, so the 2-D page does not carry it.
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

function approxTitle(params: Params): string {
  return params.approx === "ivf"
    ? `Approximate search · IndexIVFFlat (nlist ${params.nlist}, nprobe ${params.nprobe})`
    : `Approximate search · IndexHNSWFlat (M ${params.m}, efConstruction ${params.ef_construction}, efSearch ${params.ef_search})`;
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

const EXACT_TITLE = "Exact search · IndexFlatL2";

function exactNote(params: Params): string {
  return `Compares the query with every point: the true top-${params.k}.`;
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
  const search = useRequest(
    `${datasetKey}|${JSON.stringify({ ...searchBody, dataset: undefined })}`,
    (signal) => api.search(searchBody, signal),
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

  const extent = useMemo(
    () => (points.data ? squareExtent(points.data.points.map(toPoint)) : { min: -1, max: 1 }),
    [points.data],
  );
  const pick = useCallback(
    (q: number[]) => setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q })),
    [],
  );

  // The 2-D zoom window is shared by both plots and belongs to one dataset: a new dataset
  // resets it.
  const [zoom, setZoom] = useState<{ datasetKey: string; view: View }>();
  const view = zoom?.datasetKey === datasetKey ? zoom.view : undefined;
  const changeView = useCallback(
    (next: View) => setZoom({ datasetKey, view: next }),
    [datasetKey],
  );
  const zoomToNeighbors = () => {
    if (!result) return;
    const radius = result.exact.distances[result.exact.distances.length - 1] ?? 0;
    const minimum = (extent.max - extent.min) * 0.01;
    changeView(viewAround(toPoint(result.query), Math.max(radius * 2.5, minimum)));
  };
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
        <p className="note" style={{ margin: 0 }}>
          Educational {params.dim}-D view, Euclidean distance.{" "}
          {params.dim === 2
            ? "Click anywhere in either plot to search from that point."
            : "Click a point in either view to search from it."}{" "}
          Both panels show the same {params.n_points.toLocaleString()} points and the same query.
        </p>
        {points.data && params.dim === 2 && (
          <>
            <div className="toolbar">
              <button type="button" onClick={zoomToNeighbors} disabled={!result}>
                Zoom to neighbors
              </button>
              <button type="button" onClick={() => setZoom(undefined)} disabled={!view}>
                Reset view
              </button>
              <span className="note">
                Scroll or pinch to zoom, drag to pan. Both plots move together.
              </span>
            </div>
            <div className="panels">
              <div className="card">
                <h2>{EXACT_TITLE}</h2>
                <p className="note" style={{ margin: 0 }}>
                  {exactNote(params)}
                </p>
                <NeighborPlot
                  mode="exact"
                  points={points.data}
                  result={result}
                  extent={extent}
                  view={view}
                  palette={palette}
                  onPick={pick}
                  onView={changeView}
                />
              </div>
              <div className="card">
                <h2>{approxTitle(params)}</h2>
                <p className="note" style={{ margin: 0 }}>
                  {approxNote(params)}
                </p>
                <NeighborPlot
                  mode="approx"
                  points={points.data}
                  result={result}
                  extent={extent}
                  view={view}
                  palette={palette}
                  onPick={pick}
                  onView={changeView}
                />
              </div>
            </div>
          </>
        )}
        {points.data && params.dim === 3 && (
          <Suspense fallback={<p className="note">Loading the 3-D view…</p>}>
            <VectorSpace
              points={points.data}
              result={result}
              query={query}
              approx={approxLabel(params)}
              hidden={NOTHING_HIDDEN}
              onQuery={pick}
            />
          </Suspense>
        )}
        {result && <NeighborTable result={result} />}
      </section>
    </div>
  );
}
