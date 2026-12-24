/** What the page shows while it waits, so that nobody takes a slow answer for a frozen page. */
import { type ReactNode, useEffect, useState } from "react";

/** How long something has run: "8 s", "3 min 05 s", "2 h 10 min". */
export function elapsedText(ms: number): string {
  const seconds = Math.max(0, Math.floor(ms / 1_000));
  const minutes = Math.floor(seconds / 60);
  const two = (n: number) => String(n).padStart(2, "0");
  if (minutes === 0) return `${seconds} s`;
  if (minutes < 60) return `${minutes} min ${two(seconds % 60)} s`;
  return `${Math.floor(minutes / 60)} h ${two(minutes % 60)} min`;
}

/**
 * The time since `since`, or since this appeared. It moves every second, also for a user who has
 * switched animations off. Hidden from screen readers, which would read out every second.
 */
function Elapsed({ since }: { since?: number }) {
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(start);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1_000);
    return () => clearInterval(timer);
  }, []);
  return (
    <span className="elapsed" aria-hidden="true">
      {elapsedText(now - (since ?? start))}
    </span>
  );
}

/** What the page waits for, with a turning mark and the time that has passed. */
export function Waiting({
  children,
  since,
  late = false,
}: {
  children: ReactNode;
  /** When the work started, in ms; default: when this appeared. */
  since?: number;
  /** Appear only after a moment, for work that is mostly done before anyone could read this. */
  late?: boolean;
}) {
  return (
    <span className="waiting" data-late={late || undefined}>
      <span className="spinner" aria-hidden="true" />
      <span>{children}</span> <Elapsed since={since} />
    </span>
  );
}

/** Gray bars in the place of content that is on its way, with what is coming if nothing else says it. */
export function Skeleton({ rows, message }: { rows: number; message?: string }) {
  return (
    <div className="skeleton" aria-busy="true">
      {message && (
        <p className="note" role="status">
          <Waiting>{message}</Waiting>
        </p>
      )}
      <div aria-hidden="true">
        {Array.from({ length: rows }, (_, row) => (
          <span key={row} className="skeleton-line" />
        ))}
      </div>
    </div>
  );
}
