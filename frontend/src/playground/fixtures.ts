import type { ConfigResponse, Job, StoredDataset } from "../api";
import type { Jobs } from "../workspace/jobs";

/** Data for tests: the API's settings, and one stored dataset. */
export const CONFIG: ConfigResponse = {
  defaults: {
    dim: 3,
    seed: 7,
    n_points: 3_000,
    n_clusters: 12,
    spread: 0.15,
    k: 10,
    m: 3,
    ef_construction: 8,
    ef_search: 10,
    nlist: 32,
    nprobe: 1,
  },
  limits: {
    n_points: { min: 100, max: 10_000 },
    n_clusters: { min: 1, max: 30 },
    spread: { min: 0.02, max: 1 },
    k: { min: 1, max: 50 },
    m: { min: 2, max: 32 },
    ef_construction: { min: 2, max: 200 },
    ef_search: { min: 1, max: 512 },
    nlist: { min: 1, max: 256 },
    nprobe: { min: 1, max: 256 },
  },
  stored_defaults: {
    dim: 3,
    seed: 7,
    n_points: 3_000,
    n_clusters: 12,
    spread: 0.15,
    k: 10,
    m: 16,
    ef_construction: 100,
    ef_search: 100,
    nlist: 64,
    nprobe: 8,
  },
  stored_limits: {
    n_points: { min: 100, max: 10_000 },
    n_clusters: { min: 1, max: 30 },
    spread: { min: 0.02, max: 1 },
    k: { min: 1, max: 50 },
    m: { min: 2, max: 64 },
    ef_construction: { min: 2, max: 512 },
    ef_search: { min: 1, max: 512 },
    nlist: { min: 1, max: 1_024 },
    nprobe: { min: 1, max: 1_024 },
  },
  metric: "l2",
  timing_repeats: 25,
  min_points_per_cell: 39,
  dimensions: [2, 3],
};

/** A dataset whose question model is BGE-M3 on this computer. */
export const DOCS: StoredDataset = {
  name: "docs",
  dim: 1_024,
  n_base: 4_600,
  n_queries: 200,
  n_vectors: 4_800,
  n_searched: 4_800,
  public: false,
  source_hnsw: null,
  has_text: true,
  question_model: { name: "bge-m3-int8", host: null },
  live: null,
};

/** No job runs; a test names what is different. */
export const NO_JOBS: Jobs = {
  job: null,
  busy: false,
  stopping: false,
  silent: false,
  ended: 0,
  start: () => Promise.reject(new Error("no server")),
  stop: () => {},
  dismiss: () => {},
};

export const JOB: Job = {
  id: "a1",
  kind: "import",
  dataset: "docs",
  status: "running",
  message: "read 2,000 points",
  started_at: "2026-12-23T10:00:00Z",
  finished_at: null,
};

/** The words of a page, without its tags. */
export const textOf = (html: string) =>
  html
    .replace(/<[^>]+>/g, " ")
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, " ");
