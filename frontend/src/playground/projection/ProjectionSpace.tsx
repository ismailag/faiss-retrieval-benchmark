import { type ReactNode, type RefObject, useEffect, useRef, useState } from "react";
import { Waiting } from "../../waiting";
import type { SpacePoints } from "../space/encoding";
import { Axes, FocusIcon, ResetIcon } from "../space/parts";
import type { KeptCamera, ViewElements } from "../space/stage";
import { ProjectionEngine, type Selection } from "./engine";

/**
 * One full-width view of a map, colored by score. Loaded with three.js the first time the
 * projection mode draws it.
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
  /** Over the view, on the right: the selected vector. */
  inspector: ReactNode;
  /** Over the view: the numbers of the whole map. */
  headline: ReactNode;
  /** In the toolbar, before the tools of the view. */
  head?: ReactNode;
  footer: ReactNode;
  /** Set while a new map loads: the old one dims under this message. */
  redrawing?: string;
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
  inspector,
  headline,
  head,
  footer,
  redrawing,
}: ProjectionSpaceProps) {
  const stage = useRef<HTMLDivElement | null>(null);
  const parts = useRef<Partial<ViewElements>>({});
  const engine = useRef<ProjectionEngine | null>(null);
  const latest = useRef({ map, describe, onSelect });
  latest.current = { map, describe, onSelect };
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
    };
    // The playground mounts a new view when the dimension changes.
  }, [dim, camera]);

  useEffect(() => engine.current?.setPoints(points), [points]);
  useEffect(() => engine.current?.setScores(scores), [points, scores]);
  useEffect(() => engine.current?.setSelection(selection), [points, selection]);

  if (failure) {
    return (
      <section className="space" aria-label="Projection quality">
        <header className="space-head">{head}</header>
        <div className="banner">
          {failure === "webgl"
            ? "The projection view needs WebGL, which this browser does not provide."
            : "The projection view stopped: the browser lost its GPU context. Reload the page to draw it again."}
        </div>
      </section>
    );
  }

  return (
    <section className="space projection" aria-label="Projection quality">
      <header className="space-head">
        {head}
        <div className="space-tools">
          {selection && (
            <button type="button" onClick={() => engine.current?.focus()} title="Center on the selected vector (F)">
              <FocusIcon />
              Focus vector
            </button>
          )}
          <button type="button" onClick={() => engine.current?.reset()} title="Back to the starting view (R)">
            <ResetIcon />
            Reset view
          </button>
        </div>
      </header>
      <div className="space-stage" data-views={1} ref={stage} data-redrawing={redrawing ? "" : undefined}>
        {redrawing && (
          <p className="space-redrawing" role="status">
            <Waiting>{redrawing}</Waiting>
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
          aria-label={`Map colored by neighborhood recall. ${dim === 3 ? "Drag to rotate" : "Drag to pan"}, scroll to zoom, click a dot to inspect it. F focuses on it, Escape clears it, R resets the view.`}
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
        <div className="projection-headline">{headline}</div>
        {inspector}
      </div>
      <footer className="space-foot">{footer}</footer>
    </section>
  );
}
