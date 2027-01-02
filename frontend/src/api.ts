import type { components } from "./api-schema.gen";

type Schemas = components["schemas"];
export type Advice = Schemas["Advice"];
export type AdviceSetting = Schemas["Setting"];
export type BenchmarkResult = Schemas["BenchmarkResult"];
export type BenchmarkSummary = Schemas["BenchmarkSummaryOut"];
export type ConfigResponse = Schemas["ConfigResponse"];
export type DatasetParams = Schemas["DatasetParams"];
export type HealthResponse = Schemas["HealthResponse"];
export type IndexResult = Schemas["IndexResult"];
export type Job = Schemas["JobResponse"];
export type LiveSearchRequest = Schemas["LiveSearchRequest"];
export type LiveSearchResponse = Schemas["LiveSearchResponse"];
export type Measured = Schemas["Measured"];
export type NewJob =
  | Schemas["QdrantImport"]
  | Schemas["S3VectorsImport"]
  | Schemas["AdviseJob"]
  | Schemas["CheckModelJob"]
  | Schemas["EmbedJob"];
export type NeighborhoodResponse = Schemas["NeighborhoodResponse"];
export type Passage = Schemas["PassageOut"];
export type PointsResponse = Schemas["PointsResponse"];
export type PreservationResponse = Schemas["PreservationResponse"];
export type RelevanceRequest = Schemas["RelevanceRequest"];
export type RelevanceResponse = Schemas["RelevanceResponse"];
export type RelevanceStatus = Schemas["RelevanceStatusResponse"];
export type SearchCase = Schemas["SearchCase"];
export type SearchRequest = Schemas["SearchRequest"];
export type SearchResponse = Schemas["SearchResponse"];
export type StoredDataset = Schemas["StoredDatasetOut"];
export type QdrantCollection = Schemas["QdrantCollectionOut"];
export type QdrantSource = Schemas["QdrantSource"];
export type QuestionModel = Schemas["QuestionModelOut"];
export type S3VectorsIndex = Schemas["S3VectorsIndexOut"];
export type S3VectorsSource = Schemas["S3VectorsSource"];
export type StoredPointsResponse = Schemas["StoredPointsResponse"];
export type StoredSearchRequest = Schemas["StoredSearchRequest"];
export type StoredViewParams = Schemas["StoredViewParams"];

/** An HTTP error from the API, with FastAPI's `detail` turned into one readable line. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function describe(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    const detail = (body as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).join(".")}: ${d.msg}`).join("; ");
    }
  } catch {
    // Not JSON: fall through to the status text.
  }
  return response.statusText;
}

function queryString(params: object): string {
  return new URLSearchParams(Object.entries(params).map(([key, value]) => [key, String(value)])).toString();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) throw new ApiError(response.status, await describe(response));
  // 204 No Content: the request worked and has nothing to say.
  return (response.status === 204 ? undefined : await response.json()) as T;
}

function send(method: "POST" | "PUT", body: object, signal?: AbortSignal): RequestInit {
  return { method, headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal };
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  config: () => request<ConfigResponse>("/api/playground/config"),
  benchmarks: () => request<BenchmarkSummary[]>("/api/benchmarks"),
  benchmark: (name: string, signal: AbortSignal) =>
    request<BenchmarkResult>(`/api/benchmarks/${encodeURIComponent(name)}`, { signal }),
  points: (dataset: DatasetParams, signal: AbortSignal) =>
    request<PointsResponse>(`/api/playground/points?${queryString(dataset)}`, { signal }),
  search: (body: SearchRequest, signal: AbortSignal) =>
    request<SearchResponse>("/api/playground/search", send("POST", body, signal)),
  datasets: () => request<StoredDataset[]>("/api/playground/datasets"),
  storedPoints: (name: string, view: StoredViewParams, signal: AbortSignal) =>
    request<StoredPointsResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/points?${queryString(view)}`,
      { signal },
    ),
  storedPreservation: (name: string, view: StoredViewParams, signal: AbortSignal) =>
    request<PreservationResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/preservation?${queryString(view)}`,
      { signal },
    ),
  storedNeighborhood: (name: string, view: StoredViewParams, row: number, signal: AbortSignal) =>
    request<NeighborhoodResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/neighborhood?${queryString({ ...view, row })}`,
      { signal },
    ),
  /** Null when the dataset was not measured yet. */
  storedAdvice: (name: string, targetRecall: number, signal: AbortSignal) =>
    request<Advice>(
      `/api/playground/stored/${encodeURIComponent(name)}/advice?${queryString({ target_recall: targetRecall })}`,
      { signal },
    ).catch((error: unknown) => {
      if (error instanceof ApiError && error.status === 404) return null;
      throw error;
    }),
  storedSearch: (name: string, body: StoredSearchRequest, signal: AbortSignal) =>
    request<SearchResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/search`,
      send("POST", body, signal),
    ),
  liveSearch: (name: string, body: LiveSearchRequest, signal: AbortSignal) =>
    request<LiveSearchResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/live-search`,
      send("POST", body, signal),
    ),
  /** Where chunks can be rated against a question. Asking this sends nothing there. */
  relevanceStatus: (signal: AbortSignal) => request<RelevanceStatus>("/api/relevance", { signal }),
  giveRelevanceAccount: (accountId: string, apiToken: string) =>
    request<void>("/api/relevance/account", send("PUT", { account_id: accountId, api_token: apiToken })),
  /** Sends the question and the texts of these chunks to the provider, unless it rated them before. */
  storedRelevance: (name: string, body: RelevanceRequest, signal: AbortSignal) =>
    request<RelevanceResponse>(
      `/api/playground/stored/${encodeURIComponent(name)}/relevance`,
      send("POST", body, signal),
    ),
  removeDataset: (name: string) =>
    request<void>(`/api/datasets/${encodeURIComponent(name)}`, { method: "DELETE" }),
  giveModelKey: (name: string, key: string) =>
    request<void>(`/api/datasets/${encodeURIComponent(name)}/model-key`, send("PUT", { api_key: key })),
  giveSourceKey: (name: string, key: string) =>
    request<void>(`/api/datasets/${encodeURIComponent(name)}/source-key`, send("PUT", { api_key: key })),
  inspectQdrant: (source: QdrantSource, signal: AbortSignal) =>
    request<Schemas["QdrantSourceResponse"]>("/api/sources/qdrant/inspect", send("POST", source, signal)),
  inspectS3Vectors: (source: S3VectorsSource, signal: AbortSignal) =>
    request<Schemas["S3VectorsSourceResponse"]>("/api/sources/s3vectors/inspect", send("POST", source, signal)),
  jobs: () => request<Job[]>("/api/jobs"),
  job: (id: string, signal: AbortSignal) => request<Job>(`/api/jobs/${encodeURIComponent(id)}`, { signal }),
  startJob: (job: NewJob) => request<Job>("/api/jobs", send("POST", job)),
  stopJob: (id: string) => request<Job>(`/api/jobs/${encodeURIComponent(id)}`, { method: "DELETE" }),
};
