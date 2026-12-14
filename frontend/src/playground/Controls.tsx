import type { ConfigResponse } from "../api";

export interface Params {
  seed: number;
  n_points: number;
  n_clusters: number;
  spread: number;
  k: number;
  m: number;
  ef_construction: number;
  ef_search: number;
}

export function paramsFrom(defaults: ConfigResponse["defaults"]): Params {
  const value = (name: keyof Params): number => {
    const v = defaults[name];
    if (v === undefined) throw new Error(`the API sent no default for ${name}`);
    return v;
  };
  return {
    seed: value("seed"),
    n_points: value("n_points"),
    n_clusters: value("n_clusters"),
    spread: value("spread"),
    k: value("k"),
    m: value("m"),
    ef_construction: value("ef_construction"),
    ef_search: value("ef_search"),
  };
}

interface SliderProps {
  name: Exclude<keyof Params, "seed">;
  label: string;
  params: Params;
  limits: ConfigResponse["limits"];
  step?: number;
  min?: number;
  onChange: (params: Params) => void;
}

function Slider({ name, label, params, limits, step = 1, min, onChange }: SliderProps) {
  const bounds = limits[name];
  if (!bounds) return null;
  const lower = Math.max(bounds.min, min ?? bounds.min);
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
        max={bounds.max}
        step={step}
        value={params[name]}
        onChange={(event) => {
          const value = Number(event.target.value);
          const next = { ...params, [name]: value };
          // efSearch below k makes FAISS return missing ids; the API rejects it.
          if (name === "k" && next.ef_search < value) next.ef_search = value;
          onChange(next);
        }}
      />
    </div>
  );
}

export function Controls({
  params,
  limits,
  onChange,
}: {
  params: Params;
  limits: ConfigResponse["limits"];
  onChange: (params: Params) => void;
}) {
  const shared = { params, limits, onChange };
  return (
    <aside className="controls">
      <div className="card">
        <fieldset>
          <legend>2-D dataset</legend>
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
          <Slider name="ef_search" label="efSearch" min={params.k} {...shared} />
        </fieldset>
      </div>
      <div className="card">
        <fieldset>
          <legend>HNSW graph (rebuilt per change)</legend>
          <Slider name="m" label="M (links per node)" {...shared} />
          <Slider name="ef_construction" label="efConstruction" {...shared} />
        </fieldset>
      </div>
      <p className="note">
        In two dimensions HNSW rarely misses: raise M or efConstruction and the misses vanish.
        At 128 dimensions the same index misses far more often; see the Benchmarks tab.
      </p>
    </aside>
  );
}
