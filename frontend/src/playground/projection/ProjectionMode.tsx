import { type RefObject, Suspense, lazy, useEffect, useMemo, useState } from "react";
import { type StoredDataset, type StoredPointsResponse, type StoredViewParams, api } from "../../api";
import { useRequest } from "../../useRequest";
import { SpaceSkeleton } from "../space/SpaceSkeleton";
import { idOf } from "../space/encoding";
import type { KeptCamera } from "../space/stage";
import { Inspector } from "./Inspector";
import { KTimeline, PLAY_STEP_MS } from "./KTimeline";
import { ScaleLegend, percent } from "./ScaleLegend";
import { type Group, type Scores, chance, decodeScores, distribution, kStops, neighborsAt, recallAt, smooth, stopIndex } from "./scores";

const ProjectionSpace = lazy(() => import("./ProjectionSpace"));

export const TITLE = "Projection quality";

/** What the reader chose in the projection mode; the playground keeps it across mode switches. */
export interface ProjectionSettings {
  k: number;
  /** Smooth the colors over nearby dots; the numbers stay raw. */
  smoothed: boolean;
  /** The inspected vector of the map with this key; on any other map the row means nothing. */
  selected: { map: string; row: number } | null;
}

export const START_SETTINGS: ProjectionSettings = { k: 10, smoothed: false, selected: null };

/** The inspected row on the map with this key, or null. */
export function selectedRow(settings: ProjectionSettings, map: string): number | null {
  return settings.selected?.map === map ? settings.selected.row : null;
}

const count = (n: number) => n.toLocaleString("en-US");

/** The numbers of the whole map at one k, over every drawn vector. */
export function Headline({ scores, k }: { scores: Scores; k: number }) {
  const { median, none } = distribution(scores, k);
  const stats: [string, string, string][] = [
    ["Median vector", percent(median), `Half of the vectors keep at least this share of their ${k} nearest neighbors.`],
    ["Keep none", percent(none), `Vectors with none of their ${k} nearest neighbors among their ${k} nearest dots.`],
    ["Random map", percent(chance(scores.n, k), 1), `What dots placed at random would keep: ${k} of ${count(scores.n - 1)}.`],
  ];
  return (
    <>
      <h2>{TITLE}</h2>
      <p className="projection-hero">
        {percent(scores.meanRecall[k - 1] ?? Number.NaN, 1)}
        <small>
          neighborhood recall@{k} · mean of {count(scores.n)} vectors
        </small>
      </p>
      <dl className="map-stats">
        {stats.map(([label, value, hint]) => (
          <div key={label} className="map-stat" title={hint}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}

/** Synthetic points are drawn where they are: there is no projection to look at. */
export function NoProjection({
  datasets,
  onSource,
}: {
  datasets: readonly StoredDataset[];
  onSource: (name: string) => void;
}) {
  return (
    <section className="card projection-empty">
      <h2>No projection to explore yet</h2>
      <p className="note">
        The synthetic points already have 2 or 3 dimensions, so they are drawn exactly where they are and no
        neighbor is lost. Choose a stored dataset to see what its map keeps.
      </p>
      {datasets.length > 0 ? (
        <div className="toolbar">
          {datasets.map((d) => (
            <button key={d.name} type="button" onClick={() => onSource(d.name)}>
              {d.name} · {d.dim}-D
            </button>
          ))}
        </div>
      ) : (
        <p className="note">
          There is no stored dataset. Import one, then reload this page:{" "}
          <code>uv run vecbench data import ann-benchmarks --dataset glove-100-angular</code>
        </p>
      )}
    </section>
  );
}

export function ProjectionMode({
  dataset,
  view,
  map,
  mapKey,
  redrawing,
  loading,
  settings,
  onSettings,
  camera,
}: {
  /** The stored dataset's name. */
  dataset: string;
  view: StoredViewParams;
  /** The map on screen, named by `mapKey`; missing until the first one arrives. */
  map: StoredPointsResponse | undefined;
  mapKey: string;
  /** A newer map of the dataset is on its way; the one on screen no longer matches `view`. */
  redrawing: boolean;
  /** What the skeleton says before the first map. */
  loading: string;
  settings: ProjectionSettings;
  onSettings: (settings: ProjectionSettings) => void;
  camera: RefObject<KeptCamera | null>;
}) {
  // Only once the map is here: the server fits a map once per request that finds none.
  const measured = useRequest(
    map && !redrawing ? mapKey : null,
    (signal) => api.storedPreservation(dataset, view, signal).then(decodeScores),
    0,
  );
  const scores = map && measured.dataKey === mapKey ? measured.data : undefined;
  const stops = useMemo(() => (scores ? kStops(scores.kMax) : []), [scores]);
  const stop = stopIndex(stops, settings.k);
  const k = stops[stop] ?? settings.k;
  const raw = useMemo(() => (scores ? recallAt(scores, k) : null), [scores, k]);
  const colors = useMemo(
    () => (scores && raw && settings.smoothed ? smooth(scores, raw) : raw),
    [scores, raw, settings.smoothed],
  );
  const row = selectedRow(settings, mapKey);
  const nearKey = `${mapKey}#${row}`;
  const near = useRequest(
    scores && !redrawing && row !== null ? nearKey : null,
    (signal) => api.storedNeighborhood(dataset, view, row ?? 0, signal),
    0,
  );
  const neighborhood = row !== null && near.dataKey === nearKey ? near.data : undefined;
  const neighbors = useMemo(() => (neighborhood ? neighborsAt(neighborhood, k) : undefined), [neighborhood, k]);
  const [hidden, setHidden] = useState<ReadonlySet<Group>>(() => new Set());
  const selection = useMemo(
    () => (row === null ? null : { row, k, neighbors: (neighbors ?? []).filter((n) => !hidden.has(n.group)) }),
    [row, k, neighbors, hidden],
  );
  const select = (chosen: number | null) => {
    if (redrawing) return;
    onSettings({ ...settings, selected: chosen === null ? null : { map: mapKey, row: chosen } });
  };
  const spread = useMemo(() => (scores ? distribution(scores, k) : undefined), [scores, k]);

  // Playing moves k one stop at a time and ends on the last one.
  const [playing, setPlaying] = useState(false);
  const next = stops[stop + 1];
  useEffect(() => {
    if (!playing) return;
    if (next === undefined) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => onSettings({ ...settings, k: next }), PLAY_STEP_MS);
    return () => clearTimeout(timer);
  }, [playing, next, settings, onSettings]);
  const play = () => {
    // From the end, start again.
    if (!playing && next === undefined) onSettings({ ...settings, k: 1 });
    setPlaying(!playing);
  };

  if (!map) return <SpaceSkeleton message={loading} titles={[TITLE]} />;
  const dim = view.dim === 3 ? 3 : 2;
  const describe = (row: number) => {
    const share = raw?.[row];
    const id = idOf(map, row);
    return share === undefined
      ? [`id ${id}`]
      : [`id ${id}`, `keeps ${Math.round(share * k)} of ${k} neighbors · recall ${percent(share)}`];
  };
  return (
    <>
      {measured.error && <div className="banner">The map could not be measured: {measured.error}</div>}
      <Suspense fallback={<SpaceSkeleton message="Loading the projection view…" titles={[TITLE]} />}>
        <ProjectionSpace
          key={`${dataset}:${dim}`}
          dim={dim}
          points={map}
          map={mapKey}
          camera={camera}
          scores={colors}
          describe={describe}
          selection={selection}
          onSelect={select}
          inspector={
            row !== null &&
            raw && (
              <Inspector
                row={row}
                idOf={(dot) => idOf(map, dot)}
                k={k}
                recall={raw[row] ?? Number.NaN}
                datasetDim={map.dataset_dim}
                passage={neighborhood?.passage}
                neighbors={neighbors}
                error={near.error}
                hidden={hidden}
                onToggle={(group) => {
                  const next = new Set(hidden);
                  if (!next.delete(group)) next.add(group);
                  setHidden(next);
                }}
                onSelect={select}
              />
            )
          }
          redrawing={redrawing ? `Drawing the new t-SNE map of ${dataset}…` : undefined}
          headline={
            scores ? (
              <Headline scores={scores} k={k} />
            ) : (
              <>
                <h2>{TITLE}</h2>
                {!measured.error && <p className="note">Measuring every vector's neighborhood…</p>}
              </>
            )
          }
          footer={
            <>
              <div className="projection-dock">
                {scores && (
                  <KTimeline
                    scores={scores}
                    stops={stops}
                    stop={stop}
                    onK={(chosen) => {
                      setPlaying(false);
                      onSettings({ ...settings, k: chosen });
                    }}
                    selected={row ?? undefined}
                    playing={playing}
                    onPlay={play}
                  />
                )}
                <ScaleLegend
                  k={k}
                  distribution={spread}
                  mean={scores?.meanRecall[k - 1]}
                  smoothDots={scores?.dots ?? 0}
                  smoothed={settings.smoothed}
                  onSmooth={(smoothed) => onSettings({ ...settings, smoothed })}
                />
              </div>
              <p className="legend-note">
                A dot's color is the share of its {k} nearest neighbors in {map.dataset_dim}-D (cosine) that are also
                among its {k} nearest dots on the t-SNE map. Both searches are exact, over the same{" "}
                {count(map.points.length)} sampled vectors of {count(map.n_stored)}, and leave out the vector
                itself. In a denser sample the neighbors would be others.
              </p>
              <p className="space-hint">
                {dim === 3 ? "Drag to rotate · scroll to zoom · right-drag to pan" : "Drag to pan · scroll to zoom"} ·
                click a dot to inspect it · Escape clears it · R resets the view
              </p>
            </>
          }
        />
      </Suspense>
    </>
  );
}
