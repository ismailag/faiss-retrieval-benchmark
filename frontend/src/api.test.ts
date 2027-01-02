import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "./api";

function respond(body: string, status: number, statusText: string) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status, statusText })));
}

async function failure(): Promise<ApiError> {
  const error = await api.health().catch((e: unknown) => e);
  if (!(error instanceof ApiError)) throw new Error("api.health() did not reject with an ApiError");
  return error;
}

describe("answers without a body", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("reads nothing from a 204", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));

    await expect(api.removeDataset("docs")).resolves.toBeUndefined();
    await expect(api.giveModelKey("docs", "k")).resolves.toBeUndefined();
  });
});

describe("relevance", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends the account, the question and the chunks in the body, never in the address", async () => {
    const fetched = vi.fn(async (_path: string, _init?: RequestInit) => new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetched);

    await api.giveRelevanceAccount("my-account", "my-token");
    await api.storedRelevance("my docs", { question: "my question", rows: [3, 1] }, new AbortController().signal);

    expect(fetched.mock.calls.map(([path, init]) => [init?.method, path, JSON.parse(String(init?.body))])).toEqual([
      ["PUT", "/api/relevance/account", { account_id: "my-account", api_token: "my-token" }],
      ["POST", "/api/playground/stored/my%20docs/relevance", { question: "my question", rows: [3, 1] }],
    ]);
  });
});

describe("advice", () => {
  afterEach(() => vi.unstubAllGlobals());
  const advice = () => api.storedAdvice("docs", 0.95, new AbortController().signal);

  it("is null for a dataset that was not measured yet, and an error otherwise", async () => {
    respond(JSON.stringify({ detail: "no advice yet" }), 404, "Not Found");
    await expect(advice()).resolves.toBeNull();

    respond(JSON.stringify({ detail: "the vectors changed" }), 409, "Conflict");
    await expect(advice()).rejects.toThrow("the vectors changed");
  });
});

describe("API errors", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("joins FastAPI validation details into one line", async () => {
    const detail = [
      { loc: ["body", "k"], msg: "too big" },
      { loc: ["body", "query"], msg: "too short" },
    ];
    respond(JSON.stringify({ detail }), 422, "Unprocessable Entity");

    const error = await failure();

    expect(error.status).toBe(422);
    expect(error.message).toBe("body.k: too big; body.query: too short");
  });

  it("uses a string detail as it is", async () => {
    respond(JSON.stringify({ detail: "No benchmark result yet." }), 404, "Not Found");

    expect((await failure()).message).toBe("No benchmark result yet.");
  });

  it("falls back to the status text when the body is not JSON", async () => {
    respond("upstream crashed", 500, "Internal Server Error");

    const error = await failure();

    expect(error.status).toBe(500);
    expect(error.message).toBe("Internal Server Error");
  });
});
