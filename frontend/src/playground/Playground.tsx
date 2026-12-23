import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ConfigResponse,
  type DatasetParams,
  type PointsResponse,
  type SearchRequest,
  type StoredDataset,
  type StoredPointsResponse,
  type StoredSearchRequest,
  type StoredViewParams,
  api,
} from "../api";
import { useRequest } from "../useRequest";
import { AdviceCard } from "./AdviceCard";
import { AskBox, type AskState } from "./AskBox";
import { Controls, type Dimension, type Params, paramsFor, paramsFrom, searchedVectors } from "./Controls";
import { MissCost, missSentence, weakMatch } from "./MissCost";
import { MetricsBar, NeighborTable } from "./Results";
import { NoProjection, ProjectionMode, type ProjectionSettings, START_SETTINGS } from "./projection/ProjectionMode";
import { Legend } from "./space/Legend";
import { SpaceSkeleton } from "./space/SpaceSkeleton";
import type { Toggle } from "./space/encoding";
import type { KeptCamera } from "./space/stage";

// three.js loads with the vector space, the first time the playground draws it, so the
// Benchmarks tab alone does not carry it.
const VectorSpace = lazy(() => import("./space/VectorSpace"));

/** Retrieval compares exact and approximate search; projection shows what a dataset's map keeps. */
export type PlaygroundMode = "retrieval" | "projection";

const MODES: { mode: PlaygroundMode; name: string; about: string }[] = [
  { mode: "retrieval", name: "Retrieval", about: "Exact against approximate search, side by side." },
  { mode: "projection", name: "Projection", about: "How much of each vector's neighborhood the 2-D or 3-D map keeps." },
];

export function ModeSwitch({ mode, onMode }: { mode: PlaygroundMode; onMode: (mode: PlaygroundMode) => void }) {
  return (
    <div className="mode-switch">
      <div className="segmented" role="group" aria-label="playground mode">
        {MODES.map((m) => (
          <button key={m.mode} type="button" aria-pressed={m.mode === mode} onClick={() => onMode(m.mode)}>
            {m.name}
          </button>
        ))}
      </div>
      <span className="note">{MODES.find((m) => m.mode === mode)?.about}</span>
    </div>
  );
}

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
    ? `Drawing the t-SNE map of ${stored}: about 10 to 40 s for 3,000 vectors, up to about 2 minutes for 10,000 vectors in 3-D.`
    : "Loading the points…";
}

/** What the map says while a search on a stored dataset takes long, with the usual causes. */
export function searchingMessage(stored: StoredDataset, question: boolean): string {
  // Only BGE-M3 is loaded by the server; the user's own model runs elsewhere.
  const loads = question && stored.question_model?.host === null;
  const model = loads ? "The first question loads the model, up to about 40 s. " : "";
  return `Searching ${searchedVectors(stored)}. ${model}A new index over many vectors can take minutes.`;
}

/** True once `busy` has lasted `ms`: short work needs no message. */
function useLasting(busy: boolean, ms: number): boolean {
  const [lasting, setLasting] = useState(false);
  useEffect(() => {
    if (!busy) return;
    const timer = setTimeout(() => setLasting(true), ms);
    return () => {
      clearTimeout(timer);
      setLasting(false);
    };
  }, [busy, ms]);
  return busy && lasting;
}

/** A spot the user picked on one stored dataset's map; `map` names the map (its points key). */
export interface MapSpot {
  map: string;
  spot: number[];
}

/**
 * The query on a stored dataset's map: the spot last picked on this map, else its first dot.
 * The server builds the query's full vector from the dots around the spot.
 */
export function mapQuery(picked: MapSpot | null, map: string, dots: readonly (readonly number[])[]): number[] {
  return picked?.map === map ? picked.spot : [...(dots[0] ?? [])];
}

/** What a stored dataset is searched from: a spot on one map, or a question, which fits every map. */
export type Start = MapSpot | { question: string };

/** The part of a stored search request that says where to search from: a question or a spot. */
export function searchFrom(
  start: Start | null,
  map: string,
  dots: readonly (readonly number[])[],
): { question: string } | { query: number[] } {
  return start && "question" in start ? start : { query: mapQuery(start, map, dots) };
}

/**
 * Where the query is drawn on a stored dataset's map. The server places a question, so until its
 * answer is here it stays where the last answer on this map was, else on the first dot.
 */
export function queryPoint(
  from: ReturnType<typeof searchFrom>,
  answered: number[] | undefined,
  dots: readonly number[][],
): number[] {
  return "query" in from ? from.query : (answered ?? dots[0] ?? []);
}

export function Playground({ config }: { config: ConfigResponse }) {
  const [params, setParams] = useState<Params>(() => paramsFrom(config.defaults));
  // Everything a mode switch must not lose lives here: each mode's view unmounts with it.
  const [mode, setMode] = useState<PlaygroundMode>("retrieval");
  const projecting = mode === "projection";
  const [projection, setProjection] = useState<ProjectionSettings>(START_SETTINGS);
  const camera = useRef<KeptCamera | null>(null);
  // One query per dimension, so switching back keeps the last query of that view.
  const [queries, setQueries] = useState(START_QUERY);

  // A stored dataset instead of synthetic clusters: searched in full dimension with cosine,
  // drawn on a t-SNE map, from the spot the user picks on it or from a typed question.
  const datasets = useRequest("datasets", () => api.datasets(), 0);
  const [source, setSource] = useState<string | null>(null);
  const stored = datasets.data?.find((d) => d.name === source);
  const [start, setStart] = useState<Start | null>(null);
  const asked = start && "question" in start ? start.question : null;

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
    "quality" in points.data === (stored !== undefined)
      ? points.data
      : undefined;
  const map = shown && "quality" in shown ? shown : undefined;
  // The map on screen. While a new one loads, the old one stays but takes no clicks, and no
  // search starts: a spot on one map means nothing on another.
  const mapKey = points.dataKey ?? "";
  const redrawing = map !== undefined && mapKey !== pointsKey;
  const from = useMemo(() => searchFrom(start, mapKey, map?.points ?? []), [start, mapKey, map]);

  const approx = approxRequest(params);
  const syntheticBody: SearchRequest = { dataset, query: queries[params.dim], k: params.k, ...approx };
  const storedBody: StoredSearchRequest = { dataset: view, ...from, k: params.k, ...approx };
  const body = stored ? storedBody : syntheticBody;
  // The projection mode searches nothing; the last result stays for the way back.
  const searchKey =
    projecting || (stored && (map === undefined || redrawing)) ? null : `${pointsKey}|${JSON.stringify({ ...body, dataset: undefined })}`;
  const search = useRequest(
    searchKey,
    (signal) =>
      stored ? api.storedSearch(stored.name, storedBody, signal) : api.search(syntheticBody, signal),
    120,
  );
  // Draw a search result only on the points it was computed for (the key includes the
  // dimension), and only for the index the right panel names.
  const answer =
    points.dataKey !== undefined && search.dataKey?.startsWith(`${points.dataKey}|`) ? search.data : undefined;
  const result = answer?.approx_index === params.approx ? answer : undefined;
  const query = stored ? queryPoint(from, answer?.query, map?.points ?? []) : queries[params.dim];
  const pending = search.dataKey !== searchKey;
  const slow = useLasting(searchKey !== null && search.loading, 1_000);
  const askState: AskState = asked === null ? "idle" : !pending ? "answered" : search.loading ? "searching" : "idle";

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
      // A spot on the old map means nothing on the new one, which is drawn from another sample.
      if (map) {
        if (!redrawing) setStart({ map: mapKey, spot: q });
      } else setQueries((all) => (q.length === 3 ? { ...all, 3: q } : { ...all, 2: q }));
    },
    [map, mapKey, redrawing],
  );

  const choose = (name: string | null) => {
    setSource(name);
    setStart(null);
    const chosen = datasets.data?.find((d) => d.name === name);
    setParams((p) => paramsFor(chosen, stored, p, config));
  };

  const error = points.error ?? (projecting ? undefined : search.error) ?? datasets.error;

  return (
    <div className="playground">
      {error && <div className="banner">Request failed: {error}</div>}
      <ModeSwitch mode={mode} onMode={setMode} />
      {projecting && !stored && datasets.data && <NoProjection datasets={datasets.data} onSource={choose} />}
      {projecting && stored && (map || !error) && (
        <ProjectionMode
          dataset={stored.name}
          view={view}
          map={map}
          mapKey={mapKey}
          redrawing={redrawing && !points.error}
          loading={loadingMessage(stored.name)}
          settings={projection}
          onSettings={setProjection}
          camera={camera}
        />
      )}
      {!projecting && stored && (
        <AskBox
          key={stored.name}
          dataset={stored}
          askable={(datasets.data ?? []).filter((d) => d.question_model).map((d) => d.name)}
          asked={asked}
          state={askState}
          warning={result && weakMatch(result, stored.question_model)}
          outcome={result && missSentence(result)}
          onAsk={(question) => setStart({ question })}
          onSwitch={choose}
        />
      )}
      {!projecting && !shown && !error && <SpaceSkeleton message={loadingMessage(stored?.name)} />}
      {!projecting && shown && (
        <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
          <VectorSpace
            key={`${source ?? ""}:${params.dim}`}
            dim={params.dim}
            points={shown}
            map={mapKey}
            camera={camera}
            metric={map ? "cosine" : "l2"}
            waiting={
              !stored
                ? undefined
                : redrawing && !points.error
                  ? `Drawing the new t-SNE map of ${stored.name}…`
                  : slow
                    ? searchingMessage(stored, asked !== null)
                    : undefined
            }
            result={result}
            pending={pending}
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
                map={
                  map && {
                    datasetDim: map.dataset_dim,
                    nPoints: map.points.length,
                    nSearched: map.n_searched,
                    nStored: map.n_stored,
                    qualityQueries: map.quality_queries,
                    quality: map.quality,
                    asked: asked !== null,
                  }
                }
              />
            }
          />
        </Suspense>
      )}
      <Controls
        params={params}
        limits={stored ? config.stored_limits : config.limits}
        minPointsPerCell={config.min_points_per_cell}
        dimensions={config.dimensions}
        onChange={setParams}
        datasets={datasets.data ?? []}
        source={stored ? stored.name : null}
        onSource={choose}
        projection={projecting}
      />
      {!projecting && stored && (
        <AdviceCard
          key={`advice:${stored.name}`}
          dataset={stored}
          params={params}
          limits={config.stored_limits}
          minPointsPerCell={config.min_points_per_cell}
          onUse={setParams}
        />
      )}
      {!projecting && result && (
        <MetricsBar result={result} loading={search.loading || points.loading} model={stored?.question_model} />
      )}
      {!projecting && result && stored && (
        <MissCost
          result={result}
          loading={search.loading || points.loading}
        />
      )}
      {!projecting && result && <NeighborTable result={result} />}
    </div>
  );
}
