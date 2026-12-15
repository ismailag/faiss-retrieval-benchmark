import { useEffect, useState } from "react";

export interface RequestState<T> {
  data: T | undefined;
  /** The key of the request that produced `data`. */
  dataKey: string | undefined;
  error: string | undefined;
  loading: boolean;
}

/**
 * Run `run` after `delayMs` whenever `key` changes, cancel the request it replaces, and keep
 * the previous data visible while the next one loads.
 */
export function useRequest<T>(
  key: string,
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
    const controller = new AbortController();
    setState((previous) => ({ ...previous, loading: true }));
    const timer = window.setTimeout(() => {
      run(controller.signal).then(
        (data) => setState({ data, dataKey: key, error: undefined, loading: false }),
        (error: unknown) => {
          if (controller.signal.aborted) return;
          const message = error instanceof Error ? error.message : String(error);
          setState((previous) => ({ ...previous, error: message, loading: false }));
        },
      );
    }, delayMs);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
    // `key` encodes every input of `run`, so `run` itself is not a dependency.
  }, [key, delayMs]);

  return state;
}
