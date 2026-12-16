import { useEffect, useRef, useState } from "react";
import type { PointsResponse, SearchResponse } from "../../api";
import { palette } from "../../theme";
import type { Mode, Toggle } from "./encoding";
import { Engine, type ViewElements } from "./engine";

/**
 * Exact and approximate search side by side in one vector space. Loaded with three.js the
 * first time the playground draws it, so the Benchmarks tab alone does not load three.js.
 */

export interface VectorSpaceProps {
  dim: 2 | 3;
  points: PointsResponse;
  result: SearchResponse | undefined;
  /** The drawn result belongs to an earlier request (other query or parameters); it dims. */
  pending: boolean;
  /** The query the playground asked for; the result may still belong to an earlier one. */
  query: number[];
  /** The approximate index's FAISS class and parameters, for the right view's title. */
  approx: { index: string; detail: string };
  hidden: ReadonlySet<Toggle>;
  onQuery: (query: number[]) => void;
}

const TITLES: Record<Mode, string> = { exact: "Exact search", approx: "Approximate search" };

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
          <line x1={28} y1={28} x2={28} y2={28} stroke={color} strokeWidth={1.4} strokeLinecap="round" />
          <text fill={color} textAnchor="middle">
            {name.toUpperCase()}
          </text>
        </g>
      ))}
      <circle cx={28} cy={28} r={1.8} fill={palette.ink2} />
    </svg>
  );
}

export default function VectorSpace({
  dim,
  points,
  result,
  pending,
  query,
  approx,
  hidden,
  onQuery,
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
          <button type="button" onClick={() => engine.current?.focus()}>
            Focus query
          </button>
          <button type="button" onClick={() => engine.current?.reset()}>
            Reset view
          </button>
        </div>
      </header>
      <div className="space-stage" ref={stage}>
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
                <span>{mode === "exact" ? "IndexFlatL2" : approx.index}</span>
                <small>{mode === "exact" ? "every point compared" : approx.detail}</small>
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
      <p className="space-hint">
        {dim === 3
          ? "Drag to rotate · scroll to zoom · right-drag to pan · drag the query to move it (Shift: up and down) · click a point to search from it"
          : "Drag to pan · scroll to zoom · drag the query to move it · click anywhere to search from there"}
      </p>
    </section>
  );
}
