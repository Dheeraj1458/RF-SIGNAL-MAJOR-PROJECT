import { useCallback, useEffect, useRef, useState } from "react";

interface ApiState<T> {
  data: T | undefined;
  error: Error | undefined;
  loading: boolean;
  refetch: () => void;
}

interface Options {
  /** Re-run periodically while set. */
  pollMs?: number;
  /** Re-run whenever this value changes (e.g. a serialised set of query params). */
  key?: string | number;
  /** Skip fetching while false. */
  enabled?: boolean;
}

/** Tiny data-fetching hook: runs `fetcher` on mount, when `key` changes, and on `refetch`. */
export function useApi<T>(fetcher: () => Promise<T>, { pollMs, key, enabled = true }: Options = {}): ApiState<T> {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<Error>();
  const [loading, setLoading] = useState(enabled);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const requestId = useRef(0);

  const run = useCallback(async () => {
    const id = ++requestId.current;
    setLoading(true);
    try {
      const result = await fetcherRef.current();
      if (id !== requestId.current) return; // a newer request superseded this one
      setData(result);
      setError(undefined);
    } catch (err) {
      if (id !== requestId.current) return;
      setError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!enabled) {
      requestId.current++;
      setLoading(false);
      return;
    }
    void run();
    if (!pollMs) return;
    const timer = window.setInterval(() => void run(), pollMs);
    return () => window.clearInterval(timer);
  }, [run, pollMs, key, enabled]);

  return { data, error, loading, refetch: run };
}
