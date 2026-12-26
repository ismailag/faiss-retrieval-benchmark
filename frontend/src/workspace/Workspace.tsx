import { type ReactNode, Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type ConfigResponse, type StoredDataset, type StoredSearchRequest, type StoredViewParams, api } from "../api";
import { AdviceCard } from "../playground/AdviceCard";
import { AskBox, type AskState } from "../playground/AskBox";
import { MissCost, MissCostSkeleton, TextsPlaceholder, weakMatch } from "../playground/MissCost";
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
import { Skeleton } from "../waiting";
import { LiveTest } from "./LiveTest";
import { ModelSetup } from "./ModelSetup";
import { MapSettings, SearchSettings } from "./SearchSettings";
import type { Jobs } from "./jobs";

// three.js loads with the vector space, the first time a page draws it.
const VectorSpace = lazy(() => import("../playground/space/VectorSpace"));

/** What the part "More" shows, one at a time. */
type MoreTab = "real" | "numbers" | "quality";

/**
 * What "More" offers now: only what can be used. `searched` means that the page has searched,
 * `chosen` that the user picked the question or the spot, and not the page.
 */
export function moreTabs(
  { live }: StoredDataset,
  searched: boolean,
  chosen: boolean,
): { tab: MoreTab; name: string }[] {
  const tabs: { tab: MoreTab; name: string }[] = [];
  if (chosen && live !== null && live.problem === null) tabs.push({ tab: "real", name: "Your real database" });
  if (searched) tabs.push({ tab: "numbers", name: "Numbers of this search" });
  return [...tabs, { tab: "quality", name: "Map quality" }];
}

/** What the question box says: `answered` means that the texts of this question are on screen. */
export function askState(asked: boolean, answered: boolean, searching: boolean): AskState {
  if (!asked) return "idle";
  if (answered) return "answered";
  return searching ? "searching" : "idle";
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

/** A part of the page that stays closed until the user opens it. */
function Fold({
  title,
  about,
  open,
  onOpen,
  children,
}: {
  title: string;
  about: string;
  open: boolean;
  onOpen: (open: boolean) => void;
  children: ReactNode;
}) {
  return (
    <details className="fold" open={open} onToggle={(event) => onOpen(event.currentTarget.open)}>
      <summary>
        {title}
        <span className="note">{about}</span>
      </summary>
      <div className="fold-body">{children}</div>
    </details>
  );
}

/**
 * One stored dataset: ask a question, read the texts that a fast search found and lost, change the
 * search next to them. The map, the test on the real database and the numbers stay closed until
 * the user opens them. A search reads the whole dataset in its full dimension, from a typed
 * question or from the spot the user picks on the map.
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
  const [projection, setProjection] = useState<ProjectionSettings>(START_SETTINGS);
  const camera = useRef<KeptCamera | null>(null);
  const qualityCamera = useRef<KeptCamera | null>(null);
  // Without text, a spot on the map is the only thing to search from.
  const [mapOpen, setMapOpen] = useState(!dataset.has_text);
  const [moreOpen, setMoreOpen] = useState(false);
  const [moreTab, setMoreTab] = useState<MoreTab | null>(null);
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

  // Drawing the map can take a minute, so it is asked for only when the user looks at it.
  const view: StoredViewParams = { dim: params.dim, seed: params.seed, n_points: params.n_points };
  const mapWanted = JSON.stringify(view);
  const needsMap = mapOpen || (moreOpen && moreTab === "quality");
  const points = useRequest(needsMap ? mapWanted : null, (signal) => api.storedPoints(name, view, signal), 200);
  // Points of the other dimension are still here for a moment after a switch; wait for these.
  const map = points.data?.points[0]?.length === params.dim ? points.data : undefined;
  // The map on screen. While a new one loads, the old one stays but takes no clicks, and no
  // search starts from it: a spot on one map means nothing on another.
  const mapKey = points.dataKey ?? "";
  const redrawing = map !== undefined && mapKey !== mapWanted;
  const mapped = map !== undefined && !redrawing;
  const spotted = start !== null && "map" in start && start.map === mapKey;

  const mapError = points.loading ? undefined : points.error;

  // A question needs no map. With one on screen, the answer also says where the texts lie on it.
  const from = useMemo(() => searchFrom(start, mapKey, map?.points ?? []), [start, mapKey, map]);
  const body: StoredSearchRequest = { ...from, k: params.k, ...approxRequest(params) };
  const wanted = JSON.stringify(body);
  const searchKey = asked !== null || mapped ? `${mapped ? mapWanted : "no map"}|${wanted}|${attempt}` : null;
  const origin = JSON.stringify(from);
  const search = useRequest(
    searchKey,
    (signal) =>
      api
        .storedSearch(name, mapped ? { ...body, dataset: view } : body, signal)
        .then((response) => ({ origin, wanted, response })),
    120,
  );
  const searching = searchKey !== null && search.loading;
  const slow = useLasting(searching, 1_000);
  const searchError = searching ? undefined : search.error;
  // The answer to this question or spot, and never that of the one before it.
  const answer = search.data?.origin === origin && !searchError ? search.data : undefined;
  const result = answer?.response.approx_index === params.approx ? answer.response : undefined;
  // The map shows only a result that was computed for it.
  const onMap = map && search.dataKey?.startsWith(`${mapKey}|`) ? search.data?.response : undefined;
  const query = queryPoint(from, onMap?.query, map?.points ?? []);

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

  const model = dataset.question_model;
  const texts = result ? (
    // A search that only adds the places on the map changes no text.
    <MissCost result={result} loading={searching && answer?.wanted !== wanted} />
  ) : (
    dataset.has_text && !searchError && <MissCostSkeleton rows={Math.min(params.k, 10)} />
  );
  const mapProblem = mapError && <p className="problem">The map could not be drawn: {mapError}</p>;

  const searched = start !== null || points.data !== undefined;
  const tabs = moreTabs(dataset, searched, asked !== null || spotted);
  const tab = tabs.some((t) => t.tab === moreTab) ? moreTab : tabs[0]?.tab;
  const openMore = (open: boolean) => {
    setMoreOpen(open);
    // What is on screen stays, also when a question adds other tabs.
    if (open) setMoreTab(tab ?? null);
  };

  const liveSearch =
    asked !== null ? { question: asked, k: params.k } : spotted && mapped ? { dataset: view, ...from, k: params.k } : null;

  const mapPart = (
    <Fold
      title="Show the map"
      about="Your data as dots. Click a spot to search from there."
      open={mapOpen}
      onOpen={setMapOpen}
    >
      {mapOpen && (
        <>
          <MapSettings dataset={dataset} params={params} config={config} onChange={setParams} />
          {mapProblem}
          {searchError && asked === null && <p className="problem">The search failed: {searchError}</p>}
          {!map && !mapError && <SpaceSkeleton message={loadingMessage(name)} />}
          {map && (
            <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
              <VectorSpace
                key={params.dim}
                dim={params.dim}
                points={map}
                map={mapKey}
                camera={camera}
                metric="cosine"
                waiting={
                  redrawing && !mapError
                    ? `Drawing the new t-SNE map of ${name}…`
                    : slow
                      ? searchingMessage(dataset, asked !== null)
                      : undefined
                }
                result={onMap?.approx_index === params.approx ? onMap : undefined}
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
                    result={onMap?.approx_index === params.approx ? onMap : undefined}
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
          {spotted && texts}
        </>
      )}
    </Fold>
  );

  return (
    <div className="stack">
      <header className="page-head">
        <h1>{name}</h1>
        <span className="note">
          {dataset.n_vectors.toLocaleString("en-US")} vectors · {dataset.dim.toLocaleString("en-US")} dimensions
        </span>
      </header>
      <AskBox
        dataset={dataset}
        state={askState(asked !== null, answer !== undefined, searching)}
        warning={result && weakMatch(result, model)}
        error={asked === null ? undefined : searchError}
        onAsk={ask}
        onChangeModel={() => setChanging(true)}
      />
      <div className="work">
        <div className="stack">
          {dataset.has_text && (changing || !model) && (
            <ModelSetup
              dataset={dataset}
              jobs={jobs}
              taken={taken}
              onClose={model ? () => setChanging(false) : undefined}
            />
          )}
          {asked !== null && texts}
          {dataset.has_text && model && asked === null && <TextsPlaceholder k={params.k} spotted={spotted} />}
          {!dataset.has_text && mapPart}
        </div>
        <aside className="card side">
          <SearchSettings dataset={dataset} params={params} config={config} searching={searching} onChange={setParams} />
          <AdviceCard dataset={dataset} params={params} config={config} jobs={jobs} onUse={setParams} />
        </aside>
      </div>
      {dataset.has_text && mapPart}
      <Fold title="More" about={tabs.map((t) => t.name).join(" · ")} open={moreOpen} onOpen={openMore}>
        {tabs.length > 1 && (
          <div className="mode-switch">
            <div className="segmented" role="group" aria-label="What this part shows">
              {tabs.map((t) => (
                <button key={t.tab} type="button" aria-pressed={t.tab === tab} onClick={() => setMoreTab(t.tab)}>
                  {t.name}
                </button>
              ))}
            </div>
          </div>
        )}
        {tabs.some((t) => t.tab === "real") && (
          // Hidden, not gone: its last answer is still here after a look at another tab.
          <div hidden={tab !== "real"}>
            <LiveTest
              dataset={dataset}
              search={liveSearch}
              ef={appEf}
              onEf={setAppEf}
            />
          </div>
        )}
        {moreOpen &&
          tab === "numbers" &&
          (searchError ? (
            <p className="problem">The search failed: {searchError}</p>
          ) : result ? (
            <>
              <MetricsBar result={result} loading={searching} model={model} />
              <NeighborTable result={result} />
            </>
          ) : (
            <Skeleton rows={4} message="Searching…" />
          ))}
        {moreOpen && tab === "quality" && mapProblem}
        {moreOpen && tab === "quality" && (map || !mapError) && (
          <ProjectionMode
            dataset={name}
            view={view}
            map={map}
            mapKey={mapKey}
            redrawing={redrawing && !mapError}
            loading={loadingMessage(name)}
            settings={projection}
            onSettings={setProjection}
            camera={qualityCamera}
          />
        )}
      </Fold>
    </div>
  );
}
