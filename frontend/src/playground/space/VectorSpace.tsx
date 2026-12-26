import { type ReactNode, type RefObject, useEffect, useRef, useState } from "react";
import type { SearchResponse } from "../../api";
import { Waiting } from "../../waiting";
import { type Mode, type SpacePoints, TITLES, type Toggle } from "./encoding";
import { Engine } from "./engine";
import { Axes, FocusIcon, ICON, ResetIcon } from "./parts";
import type { KeptCamera, ViewElements } from "./stage";

/**
 * Exact and approximate search side by side in one vector space. Loaded with three.js the
 * first time a page draws it, so the list of datasets and the benchmarks do not load three.js.
 */

export interface VectorSpaceProps {
  dim: 2 | 3;
  points: SpacePoints;
  /** Names the points, for `camera`. */
  map: string;
  camera: RefObject<KeptCamera | null>;
  /** l2: synthetic points, searched where they are drawn. cosine: a stored dataset, searched in
   * its full dimension and drawn on a t-SNE map; the server builds the query's full vector from
   * the dots around the picked spot. */
  metric: "l2" | "cosine";
  result: SearchResponse | undefined;
  /** The drawn result belongs to an earlier request (other query or parameters); it dims. */
  pending: boolean;
  /** The query the playground asked for; the result may still belong to an earlier one. */
  query: number[];
  /** The approximate index's FAISS class and parameters, for the right view's title. */
  approx: { index: string; detail: string };
  hidden: ReadonlySet<Toggle>;
  /** Both views share one camera. */
  sync: boolean;
  onSync: (sync: boolean) => void;
  onQuery: (query: number[]) => void;
  /** The result that the list of results points at; its mark gets the ring of a hover. */
  highlight: number | null;
  /** The result whose mark is under the pointer, for the list. */
  onHover: (id: number | null) => void;
  /** In the toolbar, before the tools of the views. */
  head?: ReactNode;
  /** Drawn under the views: the legend. */
  footer?: ReactNode;
  /** Set while a new map of the same dataset or a slow search loads: what is drawn dims under
   * this message. */
  waiting?: string;
}

const LinkIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <path d="M6.6 9.4l2.8-2.8M7.2 4.6l1.1-1.1a2.6 2.6 0 013.7 3.7l-1.1 1.1M8.8 11.4l-1.1 1.1a2.6 2.6 0 01-3.7-3.7l1.1-1.1" strokeLinecap="round" />
  </svg>
);

export default function VectorSpace({
  dim,
  points,
  map,
  camera,
  metric,
  result,
  pending,
  query,
  approx,
  hidden,
  sync,
  onSync,
  onQuery,
  highlight,
  onHover,
  head,
  footer,
  waiting,
}: VectorSpaceProps) {
  const stage = useRef<HTMLDivElement | null>(null);
  const parts = useRef<Record<Mode, Partial<ViewElements>>>({ exact: {}, approx: {} });
  const engine = useRef<Engine | null>(null);
  const report = useRef(onQuery);
  report.current = onQuery;
  const reportHover = useRef(onHover);
  reportHover.current = onHover;
  const latestMap = useRef(map);
  latestMap.current = map;
  const [failure, setFailure] = useState<"webgl" | "lost" | null>(null);

  useEffect(() => {
    const element = stage.current;
    const views = {} as Record<Mode, ViewElements>;
    for (const mode of ["exact", "approx"] as const) {
      const { root, tip, axes, ticks } = parts.current[mode];
      if (!root || !tip || !axes || !ticks) return;
      views[mode] = { root, tip, axes, ticks };
    }
    if (!element) return;
    const kept = camera.current;
    let created: Engine;
    try {
      created = new Engine(element, views, {
        dim,
        camera: kept?.map === latestMap.current ? kept.camera : undefined,
        onQuery: (q) => report.current(q),
        onHover: (id) => reportHover.current(id),
        onLost: () => setFailure("lost"),
      });
    } catch {
      setFailure("webgl");
      return;
    }
    engine.current = created;
    return () => {
      const state = created.cameraState();
      if (state) camera.current = { map: latestMap.current, camera: state };
      created.dispose();
      engine.current = null;
      reportHover.current(null);
    };
    // The playground mounts a new vector space when the dimension changes.
  }, [dim, camera]);

  useEffect(() => engine.current?.setPoints(points), [points]);
  useEffect(
    () => engine.current?.setResult(result, pending, query, hidden),
    [result, pending, query, hidden],
  );
  useEffect(() => engine.current?.setSync(sync), [sync]);
  useEffect(() => engine.current?.setHighlight(highlight), [highlight]);

  if (failure) {
    return (
      <section className="space" aria-label="Vector space">
        <header className="space-head">{head}</header>
        <div className="banner">
          {failure === "webgl"
            ? "The vector space needs WebGL, which this browser does not provide. The search, the chunks and the numbers still work."
            : "The vector space stopped: the browser lost its GPU context. Reload the page to draw it again."}
        </div>
      </section>
    );
  }

  return (
    <section className="space" aria-label="Vector space">
      <header className="space-head">
        {head}
        <div className="space-tools">
          <button
            type="button"
            className="space-sync"
            aria-pressed={sync}
            title={sync ? "Both views share one camera" : "Each view has its own camera"}
            onClick={() => onSync(!sync)}
          >
            <LinkIcon />
            Sync cameras
          </button>
          <span className="space-tools-gap" aria-hidden="true" />
          <button type="button" onClick={() => engine.current?.focus()} title="Center on the query (F)">
            <FocusIcon />
            Focus query
          </button>
          <button type="button" onClick={() => engine.current?.reset()} title="Back to the starting view (R)">
            <ResetIcon />
            Reset view
          </button>
        </div>
      </header>
      <div className="space-stage" ref={stage} data-redrawing={waiting ? "" : undefined}>
        {waiting && (
          <p className="space-redrawing" role="status">
            <Waiting>{waiting}</Waiting>
          </p>
        )}
        {(["exact", "approx"] as const).map((mode) => (
          <div
            key={mode}
            className="space-view"
            ref={(element) => {
              parts.current[mode].root = element ?? undefined;
            }}
            tabIndex={0}
            role="application"
            aria-roledescription={`${dim}-D scatter plot`}
            aria-label={`${TITLES[mode]}. ${dim === 3 ? "Drag to rotate" : "Drag to pan"}, scroll to zoom. Arrow keys move the query, F focuses on it, R resets the view.`}
          >
            <div
              className="space-ticks"
              aria-hidden="true"
              ref={(element) => {
                parts.current[mode].ticks = element ?? undefined;
              }}
            />
            <div className="space-view-head">
              <h3>{TITLES[mode]}</h3>
              <div className="space-index">
                <span>{mode === "exact" ? (metric === "cosine" ? "IndexFlatIP" : "IndexFlatL2") : approx.index}</span>
                <small>{mode === "exact" ? "every point compared" : approx.detail}</small>
                {mode === "approx" && result && (
                  <small className="space-recall" data-pending={pending || undefined}>
                    recall@{result.k} {result.recall.toFixed(2)}
                  </small>
                )}
              </div>
            </div>
            <div
              className="space-tip"
              hidden
              ref={(element) => {
                parts.current[mode].tip = element ?? undefined;
              }}
            />
            <Axes
              refTo={(element) => {
                parts.current[mode].axes = element ?? undefined;
              }}
            />
          </div>
        ))}
      </div>
      {footer && <footer className="space-foot">{footer}</footer>}
    </section>
  );
}
