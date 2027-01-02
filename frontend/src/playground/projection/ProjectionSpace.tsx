import { type ReactNode, type RefObject, useEffect, useRef, useState } from "react";
import { Waiting } from "../../waiting";
import type { SpacePoints } from "../space/encoding";
import { Axes, FocusIcon, ResetIcon } from "../space/parts";
import type { KeptCamera, ViewElements } from "../space/stage";
import { type DrawnSearch, ProjectionEngine, type Selection } from "./engine";

/**
 * One full-width view of a map: its dots colored by score, and the search on it. Loaded with
 * three.js the first time the projection mode draws it.
 */

export interface ProjectionSpaceProps {
  dim: 2 | 3;
  points: SpacePoints;
  /** Names the map, for `camera`. */
  map: string;
  camera: RefObject<KeptCamera | null>;
  /** One score from 0 to 1 per dot, which gives its color; null while they are measured. */
  scores: Float32Array | null;
  /** The tooltip of a dot. */
  describe: (row: number) => string[];
  /** The dot to mark, with its neighbors. */
  selection: Selection | null;
  /** The reader clicked a dot, or (null) empty space or Escape. */
  onSelect: (row: number | null) => void;
  search: DrawnSearch;
  /** The result that the list of results points at; its mark gets the ring of a hover. */
  highlight: number | null;
  /** The result whose mark is under the pointer, for the list. */
  onHover: (id: number | null) => void;
  /** Over the view, on the right: the selected vector. */
  inspector: ReactNode;
  /** Between the view and its legend: the numbers of the whole map. */
  quality: ReactNode;
  /** Under the view, before its tools: the legend. */
  legend: ReactNode;
  /** Set while a new map or a slow search loads: what is drawn dims under this message. */
  waiting?: string;
}

export default function ProjectionSpace({
  dim,
  points,
  map,
  camera,
  scores,
  describe,
  selection,
  onSelect,
  search,
  highlight,
  onHover,
  inspector,
  quality,
  legend,
  waiting,
}: ProjectionSpaceProps) {
  const stage = useRef<HTMLDivElement | null>(null);
  const parts = useRef<Partial<ViewElements>>({});
  const engine = useRef<ProjectionEngine | null>(null);
  const latest = useRef({ map, describe, onSelect, onHover });
  latest.current = { map, describe, onSelect, onHover };
  const [failure, setFailure] = useState<"webgl" | "lost" | null>(null);

  useEffect(() => {
    const { root, tip, axes, ticks } = parts.current;
    if (!stage.current || !root || !tip || !axes || !ticks) return;
    const kept = camera.current;
    let created: ProjectionEngine;
    try {
      created = new ProjectionEngine(
        stage.current,
        { root, tip, axes, ticks },
        {
          dim,
          camera: kept?.map === latest.current.map ? kept.camera : undefined,
          describe: (row) => latest.current.describe(row),
          onSelect: (row) => latest.current.onSelect(row),
          onHover: (id) => latest.current.onHover(id),
          onLost: () => setFailure("lost"),
        },
      );
    } catch {
      setFailure("webgl");
      return;
    }
    engine.current = created;
    return () => {
      const state = created.cameraState();
      if (state) camera.current = { map: latest.current.map, camera: state };
      created.dispose();
      engine.current = null;
      latest.current.onHover(null);
    };
    // The playground mounts a new view when the dimension changes.
  }, [dim, camera]);

  useEffect(() => engine.current?.setPoints(points), [points]);
  useEffect(() => engine.current?.setScores(scores), [points, scores]);
  useEffect(() => engine.current?.setSelection(selection), [points, selection]);
  const { result, pending, query, hidden, relevance } = search;
  useEffect(
    () => engine.current?.setSearch({ result, pending, query, hidden, relevance }),
    [result, pending, query, hidden, relevance],
  );
  useEffect(() => engine.current?.setHighlight(highlight), [highlight]);

  if (failure) {
    return (
      <section className="space" aria-label="Projection">
        <div className="banner">
          {failure === "webgl"
            ? "The projection needs WebGL, which this browser does not provide. The search, the chunks and the numbers still work."
            : "The projection stopped: the browser lost its GPU context. Reload the page to draw it again."}
        </div>
      </section>
    );
  }

  return (
    <section className="space projection" aria-label="Projection">
      <div className="space-stage" data-views={1} ref={stage} data-redrawing={waiting ? "" : undefined}>
        {waiting && (
          <p className="space-redrawing" role="status">
            <Waiting>{waiting}</Waiting>
          </p>
        )}
        <div
          className="space-view"
          ref={(element) => {
            parts.current.root = element ?? undefined;
          }}
          tabIndex={0}
          role="application"
          aria-roledescription={`${dim}-D scatter plot`}
          aria-label={`Map colored by ${relevance ? "the relevance of the results" : "neighborhood recall"}. ${dim === 3 ? "Drag to rotate" : "Drag to pan"}, scroll to zoom, click a dot to inspect it. F focuses on it or on the query, Escape clears it, R resets the view.`}
        >
          {/* The map's axes have no units, so their labels stay hidden (space.css). */}
          <div
            className="space-ticks"
            aria-hidden="true"
            ref={(element) => {
              parts.current.ticks = element ?? undefined;
            }}
          />
          <div
            className="space-tip"
            hidden
            ref={(element) => {
              parts.current.tip = element ?? undefined;
            }}
          />
          <Axes
            refTo={(element) => {
              parts.current.axes = element ?? undefined;
            }}
          />
        </div>
        {inspector}
      </div>
      {quality}
      <footer className="space-foot">
        {legend}
        <div className="space-tools">
          <button
            type="button"
            onClick={() => engine.current?.focus()}
            title={`Center on the ${selection ? "selected vector" : "query"} (F)`}
          >
            <FocusIcon />
            Focus
          </button>
          <button type="button" onClick={() => engine.current?.reset()} title="Back to the starting view (R)">
            <ResetIcon />
            Reset view
          </button>
        </div>
      </footer>
    </section>
  );
}
