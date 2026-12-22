import { type ReactNode, useEffect, useRef, useState } from "react";
import type { SearchResponse } from "../../api";
import { palette } from "../../theme";
import { type Mode, type SpacePoints, TITLES, type Toggle } from "./encoding";
import { Engine } from "./engine";
import type { ViewElements } from "./stage";

/**
 * Exact and approximate search side by side in one vector space. Loaded with three.js the
 * first time the playground draws it, so the Benchmarks tab alone does not load three.js.
 */

export interface VectorSpaceProps {
  dim: 2 | 3;
  points: SpacePoints;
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
  /** Drawn under the views: the legend. */
  footer?: ReactNode;
  /** Set while a new map of the same dataset loads: the old one dims under this message. */
  redrawing?: string;
}

const AXES = [
  { name: "x", color: palette.axisX },
  { name: "y", color: palette.axisY },
  { name: "z", color: palette.axisZ },
] as const;

function Axes({ refTo }: { refTo: (element: SVGSVGElement | null) => void }) {
  return (
    <svg ref={refTo} className="space-axes" viewBox="0 0 56 56" aria-hidden="true">
      {AXES.map(({ name, color }) => (
        <g key={name} data-axis={name}>
          <line x1={28} y1={28} x2={28} y2={28} stroke={color} strokeWidth={1.6} strokeLinecap="round" />
          <text fill={color} textAnchor="middle">
            {name.toUpperCase()}
          </text>
        </g>
      ))}
      <circle cx={28} cy={28} r={1.8} fill={palette.ink2} />
    </svg>
  );
}

const ICON = { width: 15, height: 15, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: 1.4 };

const LinkIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <path d="M6.6 9.4l2.8-2.8M7.2 4.6l1.1-1.1a2.6 2.6 0 013.7 3.7l-1.1 1.1M8.8 11.4l-1.1 1.1a2.6 2.6 0 01-3.7-3.7l1.1-1.1" strokeLinecap="round" />
  </svg>
);

const FocusIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <circle cx={8} cy={8} r={2} />
    <path d="M8 1.5v2.5M8 12v2.5M1.5 8H4M12 8h2.5" strokeLinecap="round" />
  </svg>
);

const ResetIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <path d="M3 8a5 5 0 109-3" strokeLinecap="round" />
    <path d="M12.5 2v3.2H9.3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export default function VectorSpace({
  dim,
  points,
  metric,
  result,
  pending,
  query,
  approx,
  hidden,
  sync,
  onSync,
  onQuery,
  footer,
  redrawing,
}: VectorSpaceProps) {
  const stage = useRef<HTMLDivElement | null>(null);
  const parts = useRef<Record<Mode, Partial<ViewElements>>>({ exact: {}, approx: {} });
  const engine = useRef<Engine | null>(null);
  const report = useRef(onQuery);
  report.current = onQuery;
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
    let created: Engine;
    try {
      created = new Engine(element, views, {
        dim,
        onQuery: (q) => report.current(q),
        onLost: () => setFailure("lost"),
      });
    } catch {
      setFailure("webgl");
      return;
    }
    engine.current = created;
    return () => {
      created.dispose();
      engine.current = null;
    };
    // The playground mounts a new vector space when the dimension changes.
  }, [dim]);

  useEffect(() => engine.current?.setPoints(points), [points]);
  useEffect(
    () => engine.current?.setResult(result, pending, query, hidden),
    [result, pending, query, hidden],
  );
  useEffect(() => engine.current?.setSync(sync), [sync]);

  if (failure) {
    return (
      <div className="banner">
        {failure === "webgl"
          ? "The vector space needs WebGL, which this browser does not provide. The metrics and the table below still work."
          : "The vector space stopped: the browser lost its GPU context. Reload the page to draw it again."}
      </div>
    );
  }

  return (
    <section className="space" aria-label="Vector space">
      <header className="space-head">
        <h2>Vector space</h2>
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
      <div className="space-stage" ref={stage} data-redrawing={redrawing ? "" : undefined}>
        {redrawing && (
          <p className="space-redrawing" role="status">
            {redrawing}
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
      <footer className="space-foot">
        {footer}
        <p className="space-hint">
          {metric === "cosine"
            ? dim === 3
              ? "Drag to rotate · scroll to zoom · right-drag to pan · drag the query to move it (Shift: up and down) · click a dot to search from its spot"
              : "Drag to pan · scroll to zoom · drag the query to move it · click anywhere to search from that spot"
            : dim === 3
              ? "Drag to rotate · scroll to zoom · right-drag to pan · drag the query to move it (Shift: up and down) · click a point to search from it"
              : "Drag to pan · scroll to zoom · drag the query to move it · click anywhere to search from there"}
        </p>
      </footer>
    </section>
  );
}
