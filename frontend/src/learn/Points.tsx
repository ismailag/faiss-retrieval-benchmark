import { Suspense, lazy, useCallback, useRef, useState } from "react";
import { type ConfigResponse, type DatasetParams, type SearchRequest, api } from "../api";
import { Controls, DimensionChoice } from "../playground/Controls";
import { MissCost } from "../playground/MissCost";
import { MetricStrip, MetricsBar, NeighborTable } from "../playground/Results";
import { type Dimension, type Params, paramsFrom } from "../playground/params";
import { approxLabel, approxRequest, loadingMessage, method } from "../playground/query";
import { Legend, MapAbout, gestures } from "../playground/space/Legend";
import { SpaceSkeleton } from "../playground/space/SpaceSkeleton";
import type { KeptCamera } from "../playground/space/stage";
import { useHidden } from "../playground/useHidden";
import { useRequest } from "../useRequest";
import { Skeleton } from "../waiting";
import { Frame, StageHead } from "../workspace/Frame";

// three.js loads with the vector space, the first time a page draws it.
const VectorSpace = lazy(() => import("../playground/space/VectorSpace"));

/** Where the query starts in each dimension, before the first click. */
const START_QUERY: Record<Dimension, number[]> = { 2: [0.25, -0.1], 3: [0.25, -0.1, 0.1] };

/** Exact and approximate search over seeded points in 2-D or 3-D, searched where they are drawn. */
export function Points({ config }: { config: ConfigResponse }) {
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  const camera = useRef<KeptCamera | null>(null);
  // One query per dimension, so switching back keeps the last query of that view.
  const [queries, setQueries] = useState(START_QUERY);
  const [hidden, toggle] = useHidden();
  const [sync, setSync] = useState(true);
  // The list and the map show each other's result: the one under the pointer or the focus.
  const [listed, setListed] = useState<number | null>(null);
  const [marked, setMarked] = useState<number | null>(null);

  const dataset: DatasetParams = {
    dim: params.dim,
    seed: params.seed,
    n_points: params.n_points,
    n_clusters: params.n_clusters,
    spread: params.spread,
  };
  const pointsKey = JSON.stringify(dataset);
  const points = useRequest(pointsKey, (signal) => api.points(dataset, signal), 200);
  // Points of the other dimension are still here for a moment after a switch; wait for these.
  const shown = points.data?.points[0]?.length === params.dim ? points.data : undefined;

  const query = queries[params.dim];
  const body: SearchRequest = { dataset, query, k: params.k, ...approxRequest(params) };
  const searchKey = `${pointsKey}|${JSON.stringify({ ...body, dataset: undefined })}`;
  const search = useRequest(searchKey, (signal) => api.search(body, signal), 120);
  // Draw a result only on the points it was computed for (the key includes the dimension), and
  // only for the index the right view names.
  const answer =
    points.dataKey !== undefined && search.dataKey?.startsWith(`${points.dataKey}|`) ? search.data : undefined;
  const result = answer?.approx_index === params.approx ? answer : undefined;

  const pick = useCallback(
    (q: number[]) => setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q })),
    [],
  );

  const error = points.error ?? search.error;
  const [details, setDetails] = useState(false);
  const vectorSpace = shown ? (
    <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
      <VectorSpace
        key={params.dim}
        dim={params.dim}
        points={shown}
        map={points.dataKey ?? ""}
        camera={camera}
        metric="l2"
        result={result}
        pending={search.dataKey !== searchKey}
        query={query}
        approx={approxLabel(params)}
        hidden={hidden}
        sync={sync}
        onSync={setSync}
        onQuery={pick}
        highlight={listed}
        onHover={setMarked}
        footer={
          <Legend
            dim={params.dim}
            result={result}
            approx={params.approx}
            hidden={hidden}
            onToggle={toggle}
            onMap={false}
          />
        }
      />
    </Suspense>
  ) : (
    !error && <SpaceSkeleton message={loadingMessage(undefined)} />
  );
  return (
    <Frame
      title="Made-up points"
      search={
        <p className="lead">
          <strong>
            {params.n_points.toLocaleString("en-US")} made-up points in {params.dim}-D.
          </strong>{" "}
          To search, click a point or drag the query.
        </p>
      }
      metrics={
        <MetricStrip
          k={params.k}
          approx={params.approx}
          result={error ? undefined : result}
          source="The query on the map"
          searching={!error && (search.loading || points.loading)}
          drawing={false}
          details={details}
          onDetails={setDetails}
        />
      }
      stage={
        <>
          {details ? (
            <StageHead title="Query details">
              <button type="button" className="button" onClick={() => setDetails(false)}>
                Back to the map
              </button>
            </StageHead>
          ) : (
            <StageHead
              title="Vector space"
              about={
                <MapAbout dim={params.dim} result={result} method={method(params)} how={gestures(params.dim, false)} />
              }
            >
              <DimensionChoice dimensions={config.dimensions} params={params} onChange={setParams} />
            </StageHead>
          )}
          {error && <div className="banner">Request failed: {error}</div>}
          {!details && vectorSpace}
          {details && (
            <div className="view-body">
              {result ? (
                <>
                  <MetricsBar result={result} loading={search.loading || points.loading} />
                  <NeighborTable result={result} />
                </>
              ) : (
                !error && <Skeleton rows={4} message="Searching…" />
              )}
            </div>
          )}
        </>
      }
      settings={<Controls params={params} config={config} onChange={setParams} />}
      results={
        result && (
          <MissCost
            result={result}
            loading={search.loading || points.loading}
            active={marked}
            onPoint={setListed}
          />
        )
      }
    />
  );
}
