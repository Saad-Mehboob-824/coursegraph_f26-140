import { useEffect, useRef, useState } from "react";

/** Load `fetcher` now and then every `ms` while `active(data)` is true. Keeps the last
 *  good data when a poll fails, and reports the error. */
export function usePoll<T>(fetcher: () => Promise<T>, ms: number, active: (data: T | null) => boolean = () => true,
  deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const activeRef = useRef(active);
  activeRef.current = active;

  useEffect(() => {
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      let latest: T | null = null;
      try {
        latest = await fetcher();
        if (stop) return;
        setData(latest);
        setError(null);
      } catch (e) {
        if (stop) return;
        setError(e instanceof Error ? e.message : String(e));
      }
      if (!stop && activeRef.current(latest)) timer = window.setTimeout(tick, ms);
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error };
}
