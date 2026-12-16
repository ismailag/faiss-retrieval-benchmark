import { useCallback, useMemo, useState } from "react";
import { type ConfigResponse, type DatasetParams, type SearchRequest, api } from "../api";
import { usePalette } from "../theme";
import { useRequest } from "../useRequest";
import { Controls, type Params, paramsFrom } from "./Controls";
import { NeighborPlot, type View, squareExtent, toPoint, viewAround } from "./NeighborPlot";
import { MetricsBar, NeighborTable } from "./Results";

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

export function Playground({ config }: { config: ConfigResponse }) {
  const palette = usePalette();
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  const [query, setQuery] = useState<[number, number]>([0.25, -0.1]);

  const dataset: DatasetParams = {
    dim: 2,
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
  // Draw a search result only on the points it was computed for, and only for the index the
  // right panel names.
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
  const pick = useCallback((q: [number, number]) => setQuery(q), []);

  // The zoom window is shared by both plots and belongs to one dataset: a new dataset resets it.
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
        onChange={setParams}
      />
      <section className="stack">
        {error && <div className="banner">Request failed: {error}</div>}
        {result && <MetricsBar result={result} loading={search.loading || points.loading} />}
        <p className="note" style={{ margin: 0 }}>
          Educational 2-D view, Euclidean distance. Click anywhere in either plot to search from
          that point. Both panels show the same {params.n_points.toLocaleString()} points and the
          same query.
        </p>
        {points.data && (
          <div className="toolbar">
            <button type="button" onClick={zoomToNeighbors} disabled={!result}>
              Zoom to neighbors
            </button>
            <button type="button" onClick={() => setZoom(undefined)} disabled={!view}>
              Reset view
            </button>
            <span className="note">Scroll or pinch to zoom, drag to pan. Both plots move together.</span>
          </div>
        )}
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
                view={view}
                palette={palette}
                onPick={pick}
                onView={changeView}
              />
            </div>
            <div className="card">
              <h2>{approxTitle(params)}</h2>
              <p className="note" style={{ margin: 0 }}>
                {params.approx === "ivf"
                  ? "Scans the points of the nprobe cells nearest to the query (darker points, filled squares); compared against the exact result."
                  : "Walks a proximity graph; compared against the exact result."}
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
        )}
        {result && <NeighborTable result={result} />}
      </section>
    </div>
  );
}
