import { type ReactNode, Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type ConfigResponse, type StoredDataset, type StoredSearchRequest, type StoredViewParams, api } from "../api";
import { AdviceCard } from "../playground/AdviceCard";
import { AskBox, type AskState } from "../playground/AskBox";
import { DimensionChoice } from "../playground/Controls";
import { MissCost, MissCostSkeleton, TextsPlaceholder, weakMatch } from "../playground/MissCost";
import { MetricStrip, MetricsBar, NeighborTable } from "../playground/Results";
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
import { Legend, MapAbout, gestures, inspecting } from "../playground/space/Legend";
import { SpaceSkeleton } from "../playground/space/SpaceSkeleton";
import type { KeptCamera } from "../playground/space/stage";
import { useHidden } from "../playground/useHidden";
import { useRequest } from "../useRequest";
import { Skeleton } from "../waiting";
import { Frame, StageHead, ViewSwitch } from "./Frame";
import { LiveTest } from "./LiveTest";
import { ModelSetup } from "./ModelSetup";
import { RelevancePart } from "./RelevancePart";
import { SearchSettings } from "./SearchSettings";
import type { Jobs } from "./jobs";
import { relevanceOnMap, useRelevance } from "./useRelevance";

// three.js loads with the vector space, the first time a page draws it.
const VectorSpace = lazy(() => import("../playground/space/VectorSpace"));

/** What the main part shows, one at a time, and its title. */
type View = "projection" | "compare" | "numbers" | "live";
const TITLES: Record<View, string> = {
  projection: "Vector space",
  compare: "Vector space",
  numbers: "Query details",
  live: "Live database",
};

/**
 * The views to switch between: those that can be used now, and no others. The numbers of the query
 * open from the row that shows the main ones. `chosen` means that the user picked the question or
 * the spot, and not the page.
 */
export function viewsOf({ live }: StoredDataset, chosen: boolean): { view: View; name: string }[] {
  const views: { view: View; name: string }[] = [
    { view: "projection", name: "Projection" },
    { view: "compare", name: "Compare" },
  ];
  if (chosen && live !== null && live.problem === null) views.push({ view: "live", name: "Live database" });
  return views;
}

/** What the numbers under the search field are for. */
export function sourceOf(asked: boolean, picked: boolean): string {
  if (asked) return "Your question";
  return picked ? "The spot you picked" : "The first dot of the map";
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

/**
 * One stored dataset: search it, see where the results lie on its map, read the chunks that a fast
 * search found and lost, and change the search next to them. A search reads the whole dataset in
 * its full dimension, from a typed question or from the spot the user picks on the map. It does
 * not wait for the map, which can take a minute to draw.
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
  const projectionCamera = useRef<KeptCamera | null>(null);
  const compareCamera = useRef<KeptCamera | null>(null);
  const [wantedView, setWantedView] = useState<View>("projection");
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
  // The list and the map show each other's result: the one under the pointer or the focus.
  const [listed, setListed] = useState<number | null>(null);
  const [marked, setMarked] = useState<number | null>(null);

  const sample: StoredViewParams = { dim: params.dim, seed: params.seed, n_points: params.n_points };
  const mapWanted = JSON.stringify(sample);
  const points = useRequest(mapWanted, (signal) => api.storedPoints(name, sample, signal), 200);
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
        .storedSearch(name, mapped ? { ...body, dataset: sample } : body, signal)
        .then((response) => ({ origin, wanted, response, drawing: points.loading })),
    120,
  );
  const searching = searchKey !== null && search.loading;
  const slow = useLasting(searching, 1_000);
  const searchError = searching ? undefined : search.error;
  // The answer to this question or spot, and never that of the one before it.
  const answer = search.data?.origin === origin && !searchError ? search.data : undefined;
  const result = answer?.response.approx_index === params.approx ? answer.response : undefined;
  // The map shows only a result that was computed for it.
  const drawn = map && search.dataKey?.startsWith(`${mapKey}|`) ? search.data?.response : undefined;
  const onMap = drawn?.approx_index === params.approx ? drawn : undefined;
  const query = queryPoint(from, drawn?.query, map?.points ?? []);
  // Apart from the search: it never waits for the relevance, and never changes with it.
  const relevance = useRelevance(dataset, asked, result);
  const rated = relevance && relevanceOnMap(relevance);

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
  const views = viewsOf(dataset, asked !== null || spotted);
  const searched = start !== null || points.data !== undefined;
  // The live test goes away with the search it was for.
  const view = wantedView === "numbers" ? "numbers" : (views.find((v) => v.view === wantedView)?.view ?? "projection");
  const mapInView = view === "projection" || view === "compare";
  const failed = searchError && <p className="problem">The search failed: {searchError}</p>;

  const liveSearch =
    asked !== null
      ? { question: asked, k: params.k }
      : spotted && mapped
        ? { dataset: sample, ...from, k: params.k }
        : null;

  const waiting =
    redrawing && !mapError
      ? `Drawing the new t-SNE map of ${name}…`
      : slow
        ? searchingMessage(dataset, asked !== null)
        : undefined;
  const pending = search.dataKey !== searchKey;
  const legend = (scale?: ReactNode) => (
    <Legend
      dim={params.dim}
      result={onMap}
      approx={params.approx}
      hidden={hidden}
      onToggle={toggle}
      onMap
      scale={scale}
      shapesOnly={scale !== undefined && rated !== undefined}
    />
  );
  const compare = map ? (
    <Suspense fallback={<SpaceSkeleton message="Loading the vector space…" />}>
      <VectorSpace
        key={params.dim}
        dim={params.dim}
        points={map}
        map={mapKey}
        camera={compareCamera}
        metric="cosine"
        waiting={waiting}
        result={onMap}
        pending={pending}
        query={query}
        approx={approxLabel(params)}
        hidden={hidden}
        sync={sync}
        onSync={setSync}
        onQuery={pick}
        highlight={listed}
        onHover={setMarked}
        footer={legend()}
      />
    </Suspense>
  ) : (
    !mapError && <SpaceSkeleton message={loadingMessage(name)} />
  );

  const stage = (
    <>
      <StageHead
        title={TITLES[view]}
        about={
          mapInView &&
          map && (
            <MapAbout
              dim={params.dim}
              result={onMap}
              method={view === "compare" ? method(params) : ""}
              how={view === "compare" ? gestures(params.dim, true) : inspecting(params.dim)}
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
          )
        }
      >
        {mapInView && <DimensionChoice dimensions={config.dimensions} params={params} onChange={setParams} />}
        <ViewSwitch views={views} view={view} onView={setWantedView} />
      </StageHead>
      {mapInView && mapError && <p className="banner">The map could not be drawn: {mapError}</p>}
      {view === "projection" && (map || !mapError) && (
        <ProjectionMode
          dataset={name}
          view={sample}
          map={map}
          mapKey={mapKey}
          redrawing={redrawing && !mapError}
          loading={loadingMessage(name)}
          settings={projection}
          onSettings={setProjection}
          camera={projectionCamera}
          search={{ result: onMap, pending, query, hidden, relevance: rated }}
          highlight={listed}
          onHover={setMarked}
          onSearch={pick}
          waiting={waiting}
          legend={legend}
        />
      )}
      {view === "compare" && compare}
      {view === "numbers" && (
        <div className="view-body">
          {failed ??
            (result ? (
              <>
                <MetricsBar result={result} loading={searching} model={model} />
                <NeighborTable result={result} />
              </>
            ) : (
              <Skeleton rows={4} message="Searching…" />
            ))}
        </div>
      )}
      {views.some((v) => v.view === "live") && (
        // Hidden, not gone: its last answer is still here after a look at another view.
        <div className="view-body" hidden={view !== "live"}>
          <LiveTest dataset={dataset} search={liveSearch} ef={appEf} onEf={setAppEf} />
        </div>
      )}
    </>
  );

  const chunks = () => {
    if (failed) return asked === null && failed;
    if (result) {
      // A search that only adds the places on the map changes no text.
      return (
        <MissCost
          result={result}
          loading={searching && answer?.wanted !== wanted}
          warning={weakMatch(result, model)}
          relevance={
            relevance?.ratings && {
              ratings: relevance.ratings,
              order: relevance.order,
              onOrder: relevance.setOrder,
              onRetry: relevance.retry,
              onAccount: () => relevance.setOpen(true),
            }
          }
          active={marked}
          onPoint={setListed}
        />
      );
    }
    if (searching) return <MissCostSkeleton rows={Math.min(params.k, 10)} />;
    return dataset.has_text && model && <TextsPlaceholder k={params.k} />;
  };

  return (
    <Frame
      title={name}
      search={
        <AskBox
          dataset={dataset}
          state={askState(asked !== null, answer !== undefined, searching)}
          rater={relevance?.on ? relevance.status?.host : undefined}
          error={asked === null ? undefined : searchError}
          onAsk={ask}
          onChangeModel={() => setChanging(true)}
        />
      }
      metrics={
        <MetricStrip
          k={params.k}
          approx={params.approx}
          result={result}
          source={sourceOf(asked !== null, spotted)}
          searching={searching}
          drawing={answer?.drawing ?? false}
          details={view === "numbers"}
          onDetails={searched ? (open) => setWantedView(open ? "numbers" : "projection") : undefined}
        />
      }
      stage={stage}
      settings={
        <>
          <SearchSettings dataset={dataset} params={params} config={config} searching={searching} onChange={setParams} />
          <AdviceCard dataset={dataset} params={params} config={config} jobs={jobs} onUse={setParams} />
          {relevance && <RelevancePart relevance={relevance} onShowMap={() => setWantedView("projection")} />}
        </>
      }
      results={
        <>
          {dataset.has_text && (changing || !model) && (
            <ModelSetup
              dataset={dataset}
              jobs={jobs}
              taken={taken}
              onClose={model ? () => setChanging(false) : undefined}
            />
          )}
          {chunks()}
        </>
      }
    />
  );
}
