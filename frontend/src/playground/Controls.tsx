import type { ConfigResponse } from "../api";
import { type ApproxIndex, type NumericParam, type Params, consistent } from "./params";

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
  const upper = Math.min(bounds.max, max ?? bounds.max);
  return (
    <div className="control">
      <label htmlFor={name}>
        <span>{label}</span>
        <output htmlFor={name}>{params[name]}</output>
      </label>
      <input
        id={name}
        type="range"
        min={lower}
        max={upper}
        step={step}
        value={params[name]}
        onChange={(event) =>
          onChange(consistent({ ...params, [name]: Number(event.target.value) }, minPointsPerCell, searched))
        }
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
      <label htmlFor="seed">
        <span>{label}</span>
      </label>
      <input
        id="seed"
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
