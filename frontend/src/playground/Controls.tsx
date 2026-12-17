import type { ConfigResponse } from "../api";

export type ApproxIndex = "hnsw" | "ivf";

export type Dimension = 2 | 3;

export interface Params {
  approx: ApproxIndex;
  dim: Dimension;
  seed: number;
  n_points: number;
  n_clusters: number;
  spread: number;
  k: number;
  m: number;
  ef_construction: number;
  ef_search: number;
  nlist: number;
  nprobe: number;
}

type NumericParam = Exclude<keyof Params, "approx" | "dim">;

export function paramsFrom(defaults: ConfigResponse["defaults"]): Params {
  const value = (name: NumericParam): number => {
    const v = defaults[name];
    if (v === undefined) throw new Error(`the API sent no default for ${name}`);
    return v;
  };
  return {
    approx: "hnsw",
    dim: defaults.dim === 3 ? 3 : 2,
    seed: value("seed"),
    n_points: value("n_points"),
    n_clusters: value("n_clusters"),
    spread: value("spread"),
    k: value("k"),
    m: value("m"),
    ef_construction: value("ef_construction"),
    ef_search: value("ef_search"),
    nlist: value("nlist"),
    nprobe: value("nprobe"),
  };
}

/**
 * Keep the parameters the API checks together valid after one of them changed: efSearch at
 * least k (FAISS returns missing ids otherwise), at least `minPointsPerCell` points per IVF
 * cell (FAISS k-means asks for them), and nprobe at most nlist.
 */
function consistent(params: Params, minPointsPerCell: number): Params {
  const nlist = Math.max(1, Math.min(params.nlist, Math.floor(params.n_points / minPointsPerCell)));
  return {
    ...params,
    ef_search: Math.max(params.ef_search, params.k),
    nlist,
    nprobe: Math.min(params.nprobe, nlist),
  };
}

interface SliderProps {
  name: Exclude<NumericParam, "seed">;
  label: string;
  params: Params;
  limits: ConfigResponse["limits"];
  minPointsPerCell: number;
  step?: number;
  min?: number;
  max?: number;
  onChange: (params: Params) => void;
}

function Slider({
  name,
  label,
  params,
  limits,
  minPointsPerCell,
  step = 1,
  min,
  max,
  onChange,
}: SliderProps) {
  const bounds = limits[name];
  if (!bounds) return null;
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
          onChange(consistent({ ...params, [name]: Number(event.target.value) }, minPointsPerCell))
        }
      />
    </div>
  );
}

const INDEX_NAMES: Record<ApproxIndex, string> = { hnsw: "HNSW", ivf: "IVF" };

export function Controls({
  params,
  limits,
  minPointsPerCell,
  dimensions,
  onChange,
}: {
  params: Params;
  limits: ConfigResponse["limits"];
  minPointsPerCell: number;
  /** The values the API accepts for the dataset's dimension. */
  dimensions: number[];
  onChange: (params: Params) => void;
}) {
  const shared = { params, limits, minPointsPerCell, onChange };
  const ivf = params.approx === "ivf";
  return (
    <aside className="controls">
      <div className="card">
        <fieldset>
          <legend>Approximate index</legend>
          <div className="segmented" role="group" aria-label="approximate index">
            {(["hnsw", "ivf"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                aria-pressed={params.approx === kind}
                onClick={() => onChange({ ...params, approx: kind })}
              >
                {INDEX_NAMES[kind]}
              </button>
            ))}
          </div>
        </fieldset>
      </div>
      <div className="card">
        <fieldset>
          <legend>Dataset</legend>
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
          <Slider name="n_points" label="Points" step={100} {...shared} />
          <Slider name="n_clusters" label="Clusters" {...shared} />
          <Slider name="spread" label="Cluster spread" step={0.01} {...shared} />
          <div className="control">
            <label htmlFor="seed">
              <span>Seed</span>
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
        </fieldset>
      </div>
      <div className="card">
        <fieldset>
          <legend>Search</legend>
          <Slider name="k" label="Top-K" {...shared} />
          {ivf ? (
            <Slider name="nprobe" label="nprobe (cells scanned)" max={params.nlist} {...shared} />
          ) : (
            <Slider name="ef_search" label="efSearch" min={params.k} {...shared} />
          )}
        </fieldset>
      </div>
      {ivf ? (
        <div className="card">
          <fieldset>
            <legend>IVF cells (retrained per change)</legend>
            <Slider
              name="nlist"
              label="nlist (cells)"
              max={Math.floor(params.n_points / minPointsPerCell)}
              {...shared}
            />
          </fieldset>
        </div>
      ) : (
        <div className="card">
          <fieldset>
            <legend>HNSW graph (rebuilt per change)</legend>
            <Slider name="m" label="M (links per node)" {...shared} />
            <Slider name="ef_construction" label="efConstruction" {...shared} />
          </fieldset>
        </div>
      )}
      {ivf ? (
        <p className="note">
          IVF scans only the nprobe cells nearest to the query, so a true neighbor just across a
          cell border is missed. Raise nprobe to scan more cells. With small cells and nprobe 1,
          some result slots stay empty. Each cell needs at least {minPointsPerCell} points, which
          caps nlist.
        </p>
      ) : (
        <p className="note">
          In two and three dimensions HNSW misses only with a weak graph: raise M or
          efConstruction and the misses vanish. The same settings miss more often in 3-D than in
          2-D, and far more often at 100 dimensions; see the Benchmarks tab.
        </p>
      )}
    </aside>
  );
}
