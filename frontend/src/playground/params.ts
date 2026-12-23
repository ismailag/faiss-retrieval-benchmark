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

export type NumericParam = Exclude<keyof Params, "approx" | "dim">;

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
 * Where the settings of a stored dataset start: the HNSW settings of the user's own database when
 * the import found them, else normal ones, fitted to the number of vectors that a search reads.
 */
export function storedParams(dataset: StoredDataset, config: ConfigResponse): Params {
  const { stored_defaults: defaults, stored_limits: limits, min_points_per_cell } = config;
  const { source_hnsw: own, n_searched } = dataset;
  const within = (value: number, { min, max }: { min: number; max: number }) => Math.min(max, Math.max(min, value));
  return consistent(
    {
      ...paramsFrom(defaults),
      // The API asks for at least the minimum and draws what is there.
      n_points: Math.max(limits.n_points.min, Math.min(defaults.n_points, n_searched)),
      k: Math.min(defaults.k, n_searched),
      m: within(own?.m ?? defaults.m, limits.m),
      ef_construction: within(own?.ef_construction ?? defaults.ef_construction, limits.ef_construction),
    },
    min_points_per_cell,
    n_searched,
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

/** What a search on a stored dataset reads, for a sentence. */
export function searchedVectors(d: StoredDataset): string {
  const searched = d.n_searched.toLocaleString("en-US");
  return d.n_searched >= d.n_vectors
    ? `all ${searched} vectors`
    : `a sample of ${searched} of the ${d.n_vectors.toLocaleString("en-US")} vectors`;
}
