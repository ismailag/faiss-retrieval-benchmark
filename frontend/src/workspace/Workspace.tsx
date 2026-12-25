import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type ConfigResponse, type StoredDataset, type StoredSearchRequest, type StoredViewParams, api } from "../api";
import { AdviceCard } from "../playground/AdviceCard";
import { AskBox, type AskState } from "../playground/AskBox";
import { MissCost, MissCostSkeleton, weakMatch } from "../playground/MissCost";
import { MetricsBar, NeighborTable } from "../playground/Results";
import { type Params, storedParams } from "../playground/params";
import { ProjectionMode, type ProjectionSettings, START_SETTINGS } from "../playground/projection/ProjectionMode";
import {
  type Start,
  approxLabel,
  approxRequest,
  loadingMessage,
  method,
  queryPoint,
  searchFrom,
  searchingMessage,
} from "../playground/query";
import { Legend } from "../playground/space/Legend";
import { SpaceSkeleton } from "../playground/space/SpaceSkeleton";
import type { KeptCamera } from "../playground/space/stage";
import { useHidden } from "../playground/useHidden";
import { useRequest } from "../useRequest";
import { LiveTest } from "./LiveTest";
import { ModelSetup } from "./ModelSetup";
import { MapSettings, SearchSettings } from "./SearchSettings";
import type { Jobs } from "./jobs";

// three.js loads with the vector space, the first time a page draws it.
const VectorSpace = lazy(() => import("../playground/space/VectorSpace"));

/** The map shows one search, or how much of each vector's neighborhood it keeps. */
export type MapMode = "search" | "quality";

const MODES: { mode: MapMode; name: string; about: string }[] = [
  { mode: "search", name: "Search", about: "Exact against fast search, side by side." },
  { mode: "quality", name: "Map quality", about: "How much of each vector's neighborhood this map keeps." },
];

export function MapSwitch({ mode, onMode }: { mode: MapMode; onMode: (mode: MapMode) => void }) {
  return (
    <div className="mode-switch">
      <div className="segmented" role="group" aria-label="what the map shows">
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

/** What the question box says: `mapped` means that the map a question needs is here. */
export function askState(asked: boolean, mapped: boolean, search: { pending: boolean; loading: boolean }): AskState {
  if (!asked) return "idle";
  if (!mapped) return "drawing";
  if (!search.pending) return "answered";
  return search.loading ? "searching" : "idle";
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

/**
 * One stored dataset, from top to bottom: ask, read the texts that a fast search found and lost,
 * test the same search on the real database, change the search, see it on the map. A search reads
 * the whole dataset in its full dimension, from a typed question or from the spot the user picks
 * on the map.
 */
export function Workspace({
  dataset,
  config,
  jobs,
  taken,
}: {
  dataset: StoredDataset;
  config: ConfigResponse;
  jobs: Jobs;
  /** The names of the datasets that are here already. */
  taken: readonly string[];
}) {
  const { name } = dataset;
  const [params, setParams] = useState<Params>(() => storedParams(dataset, config));
  const [mode, setMode] = useState<MapMode>("search");
  const [projection, setProjection] = useState<ProjectionSettings>(START_SETTINGS);
  const camera = useRef<KeptCamera | null>(null);
  const [start, setStart] = useState<Start | null>(null);
  const asked = start !== null && "question" in start ? start.question : null;
  // Asking again after an error sends the same question once more.
  const [attempt, setAttempt] = useState(0);
  const [appEf, setAppEf] = useState("");
  // The user looks for another question model, until one passed its check.
  const [changing, setChanging] = useState(false);
  const { job } = jobs;
  const passed = job?.kind === "model_check" && job.dataset === name && job.status === "succeeded" ? job.id : null;
  useEffect(() => {
    if (passed !== null) setChanging(false);
  }, [passed]);
  const [hidden, toggle] = useHidden();
  const [sync, setSync] = useState(true);

  const view: StoredViewParams = { dim: params.dim, seed: params.seed, n_points: params.n_points };
  const mapWanted = JSON.stringify(view);
  const points = useRequest(mapWanted, (signal) => api.storedPoints(name, view, signal), 200);
  // Points of the other dimension are still here for a moment after a switch; wait for these.
  const map = points.data?.points[0]?.length === params.dim ? points.data : undefined;
  // The map on screen. While a new one loads, the old one stays but takes no clicks, and no
  // search starts: a spot on one map means nothing on another.
  const mapKey = points.dataKey ?? "";
  const redrawing = map !== undefined && mapKey !== mapWanted;
  const mapped = map !== undefined && !redrawing;

  const from = useMemo(() => searchFrom(start, mapKey, map?.points ?? []), [start, mapKey, map]);
  const body: StoredSearchRequest = { dataset: view, ...from, k: params.k, ...approxRequest(params) };
  const searchKey = mapped ? `${mapWanted}|${JSON.stringify({ ...body, dataset: undefined })}|${attempt}` : null;
  const origin = JSON.stringify(from);
  const search = useRequest(
    searchKey,
    (signal) => api.storedSearch(name, body, signal).then((response) => ({ origin, response })),
    120,
  );
  // Draw a result only on the map it was computed for, and only for the index the right view names.
  const answer = map && search.dataKey?.startsWith(`${mapKey}|`) ? search.data : undefined;
  const result = answer?.response.approx_index === params.approx ? answer.response : undefined;
  const pending = search.dataKey !== searchKey;
  const loading = search.loading || points.loading;
  const searching = searchKey !== null && search.loading;
  const slow = useLasting(searching, 1_000);
  const query = queryPoint(from, answer?.response.query, map?.points ?? []);
  const searchError = search.loading ? undefined : search.error;

  const pick = useCallback(
    (spot: number[]) => {
      if (!redrawing) setStart({ map: mapKey, spot });
    },
    [mapKey, redrawing],
  );
  const ask = (question: string) => {
    setStart({ question });
    if (search.error) setAttempt(attempt + 1);
  };

  // The texts of the question or the spot on screen, never those of the one before it. Until they
  // are here, their place shows that they are coming.
  const coming = dataset.has_text && !points.error && !searchError;
  const texts =
    start !== null &&
    (result && answer?.origin === origin ? (
      <MissCost result={result} loading={loading} />
    ) : (
      coming && <MissCostSkeleton rows={Math.min(params.k, 10)} />
    ));
  const live = (
    <LiveTest
      dataset={dataset}
      search={start !== null && mapped ? { dataset: view, ...from, k: params.k } : null}
      ef={appEf}
      onEf={setAppEf}
    />
  );
  return (
    <div className="stack">
      <header className="page-head">
        <h1>{name}</h1>
        <span className="note">
          {dataset.n_vectors.toLocaleString("en-US")} vectors · {dataset.dim.toLocaleString("en-US")} dimensions
        </span>
      </header>
      {points.error && <div className="banner">The map could not be drawn: {points.error}</div>}
      {searchError && asked === null && <div className="banner">The search failed: {searchError}</div>}
      <AskBox
        dataset={dataset}
        state={askState(asked !== null && !points.error, mapped, { pending, loading: search.loading })}
        warning={result && weakMatch(result, dataset.question_model)}
        error={asked === null ? undefined : searchError}
        onAsk={ask}
        onChangeModel={() => setChanging(true)}
      />
      {dataset.has_text && (changing || !dataset.question_model) && (
        <ModelSetup
          dataset={dataset}
          jobs={jobs}
          taken={taken}
          onClose={dataset.question_model ? () => setChanging(false) : undefined}
        />
      )}
      {asked !== null && texts}
      {(start === null || asked !== null) && live}
      <SearchSettings dataset={dataset} params={params} config={config} searching={searching} onChange={setParams} />
      <AdviceCard dataset={dataset} params={params} config={config} jobs={jobs} onUse={setParams} />
      <section className="card map-head" aria-label="Map settings">
        <MapSwitch mode={mode} onMode={setMode} />
        <MapSettings dataset={dataset} params={params} config={config} onChange={setParams} />
      </section>
      {mode === "quality" && (map || !points.error) && (
        <ProjectionMode
          dataset={name}
          view={view}
          map={map}
          mapKey={mapKey}
          redrawing={redrawing && !points.error}
          loading={loadingMessage(name)}
          settings={projection}
          onSettings={setProjection}
          camera={camera}
        />
      )}
      {mode === "search" && !map && !points.error && <SpaceSkeleton message={loadingMessage(name)} />}
      {mode === "search" && map && (
        <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
          <VectorSpace
            key={params.dim}
            dim={params.dim}
            points={map}
            map={mapKey}
            camera={camera}
            metric="cosine"
            waiting={
              redrawing && !points.error
                ? `Drawing the new t-SNE map of ${name}…`
                : slow
                  ? searchingMessage(dataset, asked !== null)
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
                map={{
                  datasetDim: map.dataset_dim,
                  nPoints: map.points.length,
                  nSearched: map.n_searched,
                  nStored: map.n_stored,
                  qualityQueries: map.quality_queries,
                  quality: map.quality,
                  asked: asked !== null,
                }}
              />
            }
          />
        </Suspense>
      )}
      {asked === null && texts}
      {start !== null && asked === null && live}
      {result && (
        <details className="details">
          <summary>Numbers of this search: recall, times and the table of results</summary>
          <MetricsBar result={result} loading={loading} model={dataset.question_model} />
          <NeighborTable result={result} />
        </details>
      )}
    </div>
  );
}
