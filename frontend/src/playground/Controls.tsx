import { type CSSProperties, useState } from "react";
import type { ConfigResponse } from "../api";
import { type ApproxIndex, type NumericParam, type Params, consistent } from "./params";

interface Range {
  lower: number;
  upper: number;
  step: number;
}

/**
 * The number that a user typed, moved into the limits, or null when the text is no number. A
 * setting takes every whole number, also between two steps of its slider.
 */
export function typedValue(text: string, { lower, upper, step }: Range): number | null {
  const value = text.trim() === "" ? Number.NaN : Number(text);
  if (!Number.isFinite(value)) return null;
  const finest = Math.min(1, step);
  // Through text, so that 12 steps of 0.01 are 0.12 and not 0.12000000000000001.
  const rounded = Number((Math.round(value / finest) * finest).toFixed(4));
  return Math.min(upper, Math.max(lower, rounded));
}

/** The value of a slider as a field: Enter or leaving it sets the value, Escape keeps the old one. */
function NumberField({
  label,
  value,
  range,
  onCommit,
}: {
  label: string;
  value: number;
  range: Range;
  onCommit: (value: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const set = (next: number | null) => {
    setDraft(null);
    if (next !== null && next !== value) onCommit(next);
  };
  const nudge = (steps: number) => set(typedValue(String(value + steps * range.step), range));
  return (
    <input
      type="text"
      className="control-value"
      inputMode="decimal"
      autoComplete="off"
      aria-label={`${label}, exact value`}
      value={draft ?? value}
      onFocus={(event) => event.target.select()}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={() => draft !== null && set(typedValue(draft, range))}
      onKeyDown={(event) => {
        if (event.key === "Enter") set(typedValue(draft ?? "", range));
        else if (event.key === "Escape") setDraft(null);
        else if (event.key === "ArrowUp") nudge(1);
        else if (event.key === "ArrowDown") nudge(-1);
        else return;
        event.preventDefault();
      }}
    />
  );
}

/** What the settings of the search and of the indexes stand for. */
export const HINTS = {
  k: "Results of a search",
  ef_search: "Candidates that a search keeps: more find more and take longer",
  m: "Links of each node of the graph",
  ef_construction: "Candidates that the build keeps for each new node",
  nprobe: "Cells that a search scans",
  nlist: "Cells of the index",
} as const;

interface SliderProps {
  name: Exclude<NumericParam, "seed">;
  label: string;
  /** What a short name stands for. */
  hint?: string;
  params: Params;
  limits: ConfigResponse["limits"];
  minPointsPerCell: number;
  /** Vectors that a search on a stored dataset reads; without it, the drawn points. */
  searched?: number;
  step?: number;
  min?: number;
  max?: number;
  onChange: (params: Params) => void;
}

export function Slider({
  name,
  label,
  hint,
  params,
  limits,
  minPointsPerCell,
  searched,
  step = 1,
  min,
  max,
  onChange,
}: SliderProps) {
  const bounds = limits[name];
  const lower = Math.max(bounds.min, min ?? bounds.min);
  const upper = Math.max(lower, Math.min(bounds.max, max ?? bounds.max));
  const value = params[name];
  const set = (next: number) => onChange(consistent({ ...params, [name]: next }, minPointsPerCell, searched));
  const filled = upper > lower ? ((value - lower) / (upper - lower)) * 100 : 0;
  return (
    <div className="control">
      <label htmlFor={name} title={hint}>
        {label}
      </label>
      <input
        id={name}
        type="range"
        style={{ "--filled": `${filled}%` } as CSSProperties}
        min={lower}
        max={upper}
        step={step}
        value={value}
        onChange={(event) => set(Number(event.target.value))}
      />
      <NumberField label={label} value={value} range={{ lower, upper, step }} onCommit={set} />
    </div>
  );
}

export function SeedInput({
  label,
  params,
  onChange,
}: {
  label: string;
  params: Params;
  onChange: (params: Params) => void;
}) {
  return (
    <div className="control">
      <label htmlFor="seed">{label}</label>
      <input
        id="seed"
        className="control-value"
        type="number"
        min={0}
        value={params.seed}
        onChange={(event) => {
          const seed = Math.max(0, Math.floor(Number(event.target.value) || 0));
          onChange({ ...params, seed });
        }}
      />
    </div>
  );
}

const INDEX_NAMES: Record<ApproxIndex, string> = { hnsw: "HNSW", ivf: "IVF Flat" };

export function IndexChoice({
  params,
  tooFewForCells = false,
  onChange,
}: {
  params: Params;
  /** The data cannot fill one IVF cell. */
  tooFewForCells?: boolean;
  onChange: (params: Params) => void;
}) {
  return (
    <select
      className="pick"
      aria-label="Approximate index"
      value={params.approx}
      onChange={(event) => onChange({ ...params, approx: event.target.value === "ivf" ? "ivf" : "hnsw" })}
    >
      {(["hnsw", "ivf"] as const).map((kind) => (
        <option key={kind} value={kind} disabled={kind === "ivf" && tooFewForCells}>
          {INDEX_NAMES[kind]}
          {kind === "ivf" && tooFewForCells && " (too few vectors)"}
        </option>
      ))}
    </select>
  );
}

export function DimensionChoice({
  dimensions,
  params,
  onChange,
}: {
  /** The values the API accepts. */
  dimensions: number[];
  params: Params;
  onChange: (params: Params) => void;
}) {
  return (
    <div className="segmented plain" role="group" aria-label="dimensions">
      {dimensions.map((dim) => (
        <button
          key={dim}
          type="button"
          aria-pressed={params.dim === dim}
          onClick={() => onChange({ ...params, dim: dim === 3 ? 3 : 2 })}
        >
          {dim}-D
        </button>
      ))}
    </div>
  );
}

/** What each index misses and how to change that; `points` names what a cell holds. */
export function ivfHint(minPointsPerCell: number, points: string): string {
  return (
    "IVF scans only the nprobe cells nearest to the query, so a true neighbor just across a cell border is " +
    "missed. Raise nprobe to scan more cells. With small cells and nprobe 1, some result slots stay empty. " +
    `Each cell needs at least ${minPointsPerCell} ${points}, which caps nlist.`
  );
}

/** The settings of the made-up points: the seeded clusters and the index over them. */
export function Controls({
  params,
  config,
  onChange,
}: {
  params: Params;
  config: ConfigResponse;
  onChange: (params: Params) => void;
}) {
  const ivf = params.approx === "ivf";
  const minPointsPerCell = config.min_points_per_cell;
  const shared = { params, limits: config.limits, minPointsPerCell, onChange };
  return (
    <section className="settings" aria-label="Settings of the points and the search">
      <header className="side-head">
        <h2>Retrieval</h2>
        <IndexChoice params={params} onChange={onChange} />
      </header>
      <Slider name="k" label="Top K" hint={HINTS.k} {...shared} />
      {ivf ? (
        <>
          <Slider name="nprobe" label="nprobe" hint={HINTS.nprobe} max={params.nlist} {...shared} />
          <Slider name="nlist" label="nlist" hint={HINTS.nlist} max={Math.floor(params.n_points / minPointsPerCell)} {...shared} />
        </>
      ) : (
        <>
          <Slider name="ef_search" label="efSearch" hint={HINTS.ef_search} min={params.k} {...shared} />
          <Slider name="m" label="M" hint={HINTS.m} {...shared} />
          <Slider name="ef_construction" label="efConstruction" hint={HINTS.ef_construction} {...shared} />
        </>
      )}
      <details className="more">
        <summary>
          Points
          <span className="note">
            {params.n_points.toLocaleString("en-US")} in {params.n_clusters} clusters
          </span>
        </summary>
        <div className="more-body">
          <Slider name="n_points" label="Points" step={100} {...shared} />
          <Slider name="n_clusters" label="Clusters" {...shared} />
          <Slider name="spread" label="Cluster spread" step={0.01} {...shared} />
          <SeedInput label="Seed" params={params} onChange={onChange} />
        </div>
      </details>
      <details className="more">
        <summary>
          Why does it miss?
          <span className="note">{ivf ? "Cells, retrained per change" : "Graph, rebuilt per change"}</span>
        </summary>
        <p className="note more-body">
          {ivf
            ? ivfHint(minPointsPerCell, "points")
            : "In two and three dimensions HNSW misses only with a weak graph: raise M or efConstruction and the misses vanish. The same settings miss more often in 3-D than in 2-D, and far more often at 100 dimensions; see Benchmarks."}
        </p>
      </details>
    </section>
  );
}
