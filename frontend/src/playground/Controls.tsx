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

interface SliderProps {
  name: Exclude<NumericParam, "seed">;
  label: string;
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
      <label htmlFor={name}>{label}</label>
      <NumberField label={label} value={value} range={{ lower, upper, step }} onCommit={set} />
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

const INDEX_NAMES: Record<ApproxIndex, string> = { hnsw: "HNSW", ivf: "IVF" };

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
    <div className="segmented" role="group" aria-label="approximate index">
      {(["hnsw", "ivf"] as const).map((kind) => (
        <button
          key={kind}
          type="button"
          aria-pressed={params.approx === kind}
          disabled={kind === "ivf" && tooFewForCells}
          title={kind === "ivf" && tooFewForCells ? "The data has too few vectors for one IVF cell" : undefined}
          onClick={() => onChange({ ...params, approx: kind })}
        >
          {INDEX_NAMES[kind]}
        </button>
      ))}
    </div>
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
    <div className="segmented" role="group" aria-label="dimensions">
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
    <section className="controls card" aria-label="Settings of the points and the search">
      <fieldset className="controls-index">
        <legend>Approximate index</legend>
        <IndexChoice params={params} onChange={onChange} />
        <span className="controls-label">Dimensions</span>
        <DimensionChoice dimensions={config.dimensions} params={params} onChange={onChange} />
      </fieldset>
      <fieldset className="controls-dataset">
        <legend>Points</legend>
        <Slider name="n_points" label="Points" step={100} {...shared} />
        <Slider name="n_clusters" label="Clusters" {...shared} />
        <Slider name="spread" label="Cluster spread" step={0.01} {...shared} />
        <SeedInput label="Seed" params={params} onChange={onChange} />
      </fieldset>
      <fieldset>
        <legend>Search</legend>
        <Slider name="k" label="Top-K" {...shared} />
        {ivf ? (
          <Slider name="nprobe" label="nprobe (cells scanned)" max={params.nlist} {...shared} />
        ) : (
          <Slider name="ef_search" label="efSearch" min={params.k} {...shared} />
        )}
      </fieldset>
      {ivf ? (
        <fieldset>
          <legend>IVF cells · retrained per change</legend>
          <Slider
            name="nlist"
            label="nlist (cells)"
            max={Math.floor(params.n_points / minPointsPerCell)}
            {...shared}
          />
        </fieldset>
      ) : (
        <fieldset>
          <legend>HNSW graph · rebuilt per change</legend>
          <Slider name="m" label="M (links per node)" {...shared} />
          <Slider name="ef_construction" label="efConstruction" {...shared} />
        </fieldset>
      )}
      <p className="note controls-note">
        {ivf
          ? ivfHint(minPointsPerCell, "points")
          : "In two and three dimensions HNSW misses only with a weak graph: raise M or efConstruction and the misses vanish. The same settings miss more often in 3-D than in 2-D, and far more often at 100 dimensions; see Benchmarks."}
      </p>
    </section>
  );
}
