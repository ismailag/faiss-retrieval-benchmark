import { useState } from "react";
import type { ConfigResponse, StoredDataset } from "../api";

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
  return {
    approx: "hnsw",
    dim: defaults.dim === 3 ? 3 : 2,
    seed: defaults.seed,
    n_points: defaults.n_points,
    n_clusters: defaults.n_clusters,
    spread: defaults.spread,
    k: defaults.k,
    m: defaults.m,
    ef_construction: defaults.ef_construction,
    ef_search: defaults.ef_search,
    nlist: defaults.nlist,
    nprobe: defaults.nprobe,
  };
}

/**
 * The parameters after the dataset changed from `before` to `chosen` (undefined: synthetic
 * clusters). The index settings start again when the kind of data changes: synthetic points start
 * on a weak graph that shows misses, and real data on the settings of its own database, or else on
 * normal ones. Between two stored datasets they stay, so the datasets can be compared.
 */
export function paramsFor(
  chosen: StoredDataset | undefined,
  before: StoredDataset | undefined,
  params: Params,
  config: ConfigResponse,
): Params {
  const sameKind = (chosen === undefined) === (before === undefined);
  const { m, ef_construction, ef_search, nlist, nprobe } = sameKind
    ? params
    : chosen
      ? config.stored_defaults
      : config.defaults;
  const own = sameKind ? null : chosen?.source_hnsw;
  const within = (value: number, { min, max }: { min: number; max: number }) => Math.min(max, Math.max(min, value));
  const n_points = Math.min(params.n_points, chosen?.n_searched ?? params.n_points);
  return consistent(
    {
      ...params,
      n_points,
      m: own ? within(own.m, config.stored_limits.m) : m,
      ef_construction: own ? within(own.ef_construction, config.stored_limits.ef_construction) : ef_construction,
      ef_search,
      nlist,
      nprobe,
    },
    config.min_points_per_cell,
    chosen?.n_searched,
  );
}

/**
 * Keep the parameters the API checks together valid after one of them changed: efSearch at
 * least k (FAISS returns missing ids otherwise), at least `minPointsPerCell` searched points per
 * IVF cell (FAISS k-means asks for them), and nprobe at most nlist. A search on synthetic data
 * reads the drawn points; on a stored dataset it reads `searched` vectors, drawn or not.
 */
export function consistent(params: Params, minPointsPerCell: number, searched = params.n_points): Params {
  const nlist = Math.max(1, Math.min(params.nlist, Math.floor(searched / minPointsPerCell)));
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
  searched: number | undefined;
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

const INDEX_NAMES: Record<ApproxIndex, string> = { hnsw: "HNSW", ivf: "IVF" };

/** One line per stored dataset in the dataset menu. */
export function datasetLabel(d: StoredDataset): string {
  return `${d.name} · ${d.dim}-D · ${d.n_vectors.toLocaleString("en-US")} vectors`;
}

/** What a search on a stored dataset reads, for a sentence. */
export function searchedVectors(d: StoredDataset): string {
  const searched = d.n_searched.toLocaleString("en-US");
  return d.n_searched >= d.n_vectors
    ? `all ${searched} vectors`
    : `a sample of ${searched} of the ${d.n_vectors.toLocaleString("en-US")} vectors`;
}

export function Controls({
  params,
  limits,
  minPointsPerCell,
  dimensions,
  onChange,
  datasets,
  source,
  onSource,
  projection = false,
}: {
  params: Params;
  limits: ConfigResponse["limits"];
  minPointsPerCell: number;
  /** The values the API accepts for the dataset's dimension. */
  dimensions: number[];
  onChange: (params: Params) => void;
  /** Stored datasets the playground can use instead of synthetic clusters. */
  datasets: StoredDataset[];
  /** The chosen stored dataset's name; null for synthetic clusters. */
  source: string | null;
  onSource: (name: string | null) => void;
  /** The projection mode searches nothing: leave out the index and the search. */
  projection?: boolean;
}) {
  const ivf = params.approx === "ivf";
  const stored = datasets.find((d) => d.name === source);
  const searched = stored?.n_searched;
  const shared = { params, limits, minPointsPerCell, searched, onChange };

  // The index over a whole stored dataset can take half a minute to build, so its build settings
  // wait here for the button. A draft holds only for the dataset and the index it was made on.
  const base = JSON.stringify([source, params.approx, params.m, params.ef_construction, params.nlist]);
  const [draft, setDraft] = useState<{ base: string; params: Params } | null>(null);
  const edited =
    stored && draft?.base === base
      ? { ...params, m: draft.params.m, ef_construction: draft.params.ef_construction, nlist: draft.params.nlist }
      : params;
  const build = stored
    ? { ...shared, params: edited, onChange: (next: Params) => setDraft({ base, params: next }) }
    : shared;
  const changed =
    edited.m !== params.m || edited.ef_construction !== params.ef_construction || edited.nlist !== params.nlist;
  const rebuild = stored && (
    <button
      type="button"
      className="controls-rebuild"
      disabled={!changed}
      onClick={() => onChange(consistent(edited, minPointsPerCell, searched))}
    >
      Rebuild the index
    </button>
  );
  return (
    <section className="controls card" data-projection={projection || undefined} aria-label="Playground parameters">
      <fieldset className="controls-index">
        <legend>{projection ? "Dimensions" : "Approximate index"}</legend>
        {!projection && (
          <>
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
            <span className="controls-label">Dimensions</span>
          </>
        )}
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
      </fieldset>
      <fieldset className="controls-dataset">
        <legend>Dataset</legend>
        <div className="control control-wide">
          <label htmlFor="source">
            <span>Vectors</span>
          </label>
          <select id="source" value={source ?? ""} onChange={(event) => onSource(event.target.value || null)}>
            <option value="">Synthetic clusters (seeded)</option>
            {datasets.map((d) => (
              <option key={d.name} value={d.name}>
                {datasetLabel(d)}
              </option>
            ))}
          </select>
        </div>
        <Slider
          name="n_points"
          label={stored ? "Dots on the map" : "Points"}
          step={100}
          max={stored?.n_searched}
          {...shared}
        />
        {!stored && <Slider name="n_clusters" label="Clusters" {...shared} />}
        {!stored && <Slider name="spread" label="Cluster spread" step={0.01} {...shared} />}
        <div className="control">
          <label htmlFor="seed">
            <span>{stored ? "Sample seed" : "Seed"}</span>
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
      {!projection && (
        <>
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
              <legend>IVF cells{stored ? "" : " · retrained per change"}</legend>
              <Slider
                name="nlist"
                label="nlist (cells)"
                max={Math.floor((searched ?? params.n_points) / minPointsPerCell)}
                {...build}
              />
              {rebuild}
            </fieldset>
          ) : (
            <fieldset>
              <legend>HNSW graph{stored ? "" : " · rebuilt per change"}</legend>
              <Slider name="m" label="M (links per node)" {...build} />
              <Slider name="ef_construction" label="efConstruction" {...build} />
              {rebuild}
            </fieldset>
          )}
          <p className="note controls-note">
            {stored
              ? `The search runs on ${searchedVectors(stored)} of ${stored.name}, in all ${stored.dim} dimensions, with cosine similarity, as in the Benchmarks tab. The map draws ${params.n_points < stored.n_searched ? `${params.n_points.toLocaleString("en-US")} of them` : "each of them"}. `
              : ""}
            {ivf
              ? `IVF scans only the nprobe cells nearest to the query, so a true neighbor just across a cell border is missed. Raise nprobe to scan more cells. With small cells and nprobe 1, some result slots stay empty. Each cell needs at least ${minPointsPerCell} points, which caps nlist.`
              : stored
                ? "HNSW misses when the graph is weak or the search keeps too few candidates: raise M, efConstruction or efSearch. The map's dimension does not change the search."
                : "In two and three dimensions HNSW misses only with a weak graph: raise M or efConstruction and the misses vanish. The same settings miss more often in 3-D than in 2-D, and far more often at 100 dimensions; see the Benchmarks tab."}
          </p>
        </>
      )}
    </section>
  );
}
