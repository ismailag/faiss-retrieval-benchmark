import { useEffect, useState } from "react";

export interface RequestState<T> {
  data: T | undefined;
  /** The key of the request that produced `data`. */
  dataKey: string | undefined;
  error: string | undefined;
  /** The key of the request that failed with `error`. */
  errorKey?: string;
  loading: boolean;
}

/**
 * Call `run` after `delayMs`, then report its data or its error. Returns a cancel function:
 * before the delay it stops `run` from starting; after it, it aborts the request, and the
 * rejection the abort causes is not reported.
 */
export function startRequest<T>(
  run: (signal: AbortSignal) => Promise<T>,
  delayMs: number,
  handlers: { onData: (data: T) => void; onError: (message: string) => void },
): () => void {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    run(controller.signal).then(handlers.onData, (error: unknown) => {
      if (controller.signal.aborted) return;
      handlers.onError(error instanceof Error ? error.message : String(error));
    });
  }, delayMs);
  return () => {
    clearTimeout(timer);
    controller.abort();
  };
}

/**
 * Run `run` after `delayMs` whenever `key` changes, cancel the request it replaces, and keep
 * the previous data visible while the next one loads. A null key asks for nothing yet: the
 * request it replaces is cancelled and the previous data stays.
 */
export function useRequest<T>(
  key: string | null,
  run: (signal: AbortSignal) => Promise<T>,
  delayMs: number,
): RequestState<T> {
  const [state, setState] = useState<RequestState<T>>({
    data: undefined,
    dataKey: undefined,
    error: undefined,
    loading: true,
  });

  useEffect(() => {
    if (key === null) return;
    setState((previous) => ({ ...previous, loading: true }));
    return startRequest(run, delayMs, {
      onData: (data) => setState({ data, dataKey: key, error: undefined, loading: false }),
      onError: (message) => setState((previous) => ({ ...previous, error: message, errorKey: key, loading: false })),
    });
    // `key` encodes every input of `run`, so `run` itself is not a dependency.
  }, [key, delayMs]);

  return state;
}
