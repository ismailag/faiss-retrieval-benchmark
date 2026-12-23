import { useCallback, useState } from "react";
import type { Toggle } from "./space/encoding";

/** The result classes that the legend hides in both views, and a switch for each. */
export function useHidden(): [ReadonlySet<Toggle>, (toggle: Toggle) => void] {
  const [hidden, setHidden] = useState<ReadonlySet<Toggle>>(() => new Set());
  const toggle = useCallback(
    (t: Toggle) =>
      setHidden((all) => {
        const next = new Set(all);
        if (!next.delete(t)) next.add(t);
        return next;
      }),
    [],
  );
  return [hidden, toggle];
}
