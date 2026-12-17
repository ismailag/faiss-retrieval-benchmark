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
