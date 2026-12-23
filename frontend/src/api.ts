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
export type Measured = Schemas["Measured"];
export type NeighborhoodResponse = Schemas["NeighborhoodResponse"];
export type Passage = Schemas["PassageOut"];
export type PointsResponse = Schemas["PointsResponse"];
export type PreservationResponse = Schemas["PreservationResponse"];
export type SearchCase = Schemas["SearchCase"];
export type SearchRequest = Schemas["SearchRequest"];
export type SearchResponse = Schemas["SearchResponse"];
export type StoredDataset = Schemas["StoredDatasetOut"];
export type QuestionModel = Schemas["QuestionModelOut"];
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
  return (await response.json()) as T;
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
    request<SearchResponse>("/api/playground/search", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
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
  storedAdvice: (name: string, targetRecall: number, signal: AbortSignal) =>
    request<Advice>(
      `/api/playground/stored/${encodeURIComponent(name)}/advice?${queryString({ target_recall: targetRecall })}`,
      { signal },
    ),
  storedSearch: (name: string, body: StoredSearchRequest, signal: AbortSignal) =>
    request<SearchResponse>(`/api/playground/stored/${encodeURIComponent(name)}/search`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
};
