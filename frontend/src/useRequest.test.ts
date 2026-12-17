import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { startRequest } from "./useRequest";

describe("startRequest", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("runs after the delay and reports the data", async () => {
    const run = vi.fn((_signal: AbortSignal) => Promise.resolve("points"));
    const onData = vi.fn();
    const onError = vi.fn();

    startRequest(run, 200, { onData, onError });
    await vi.advanceTimersByTimeAsync(199);
    expect(run).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);

    expect(run).toHaveBeenCalledOnce();
    expect(onData).toHaveBeenCalledWith("points");
    expect(onError).not.toHaveBeenCalled();
  });

  it("never starts a request cancelled during the delay", async () => {
    const run = vi.fn((_signal: AbortSignal) => Promise.resolve("points"));

    const cancel = startRequest(run, 200, { onData: vi.fn(), onError: vi.fn() });
    cancel();
    await vi.advanceTimersByTimeAsync(1_000);

    expect(run).not.toHaveBeenCalled();
  });

  it("aborts a running request and does not report the abort as an error", async () => {
    let signal: AbortSignal | undefined;
    const run = (s: AbortSignal) =>
      new Promise<string>((_resolve, reject) => {
        signal = s;
        s.addEventListener("abort", () => reject(new Error("aborted")));
      });
    const onError = vi.fn();

    const cancel = startRequest(run, 0, { onData: vi.fn(), onError });
    await vi.advanceTimersByTimeAsync(0);
    cancel();
    await vi.advanceTimersByTimeAsync(0);

    expect(signal?.aborted).toBe(true);
    expect(onError).not.toHaveBeenCalled();
  });

  it("reports a failed request by its message", async () => {
    const onError = vi.fn();

    startRequest(() => Promise.reject(new Error("422: k too big")), 0, { onData: vi.fn(), onError });
    await vi.advanceTimersByTimeAsync(0);

    expect(onError).toHaveBeenCalledWith("422: k too big");
  });
});
