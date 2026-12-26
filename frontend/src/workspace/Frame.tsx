import type { ReactNode } from "react";

/**
 * The workspace: the search, its numbers and the map in the main part, the settings and the results
 * next to it. It fills the window. The map takes the space that is left, and the settings and the
 * results scroll on their own, so the map stays in sight.
 */
export function Frame({
  title,
  about,
  search,
  metrics,
  stage,
  settings,
  results,
}: {
  title: string;
  /** What the title names, in a few words. */
  about: string;
  search: ReactNode;
  /** One row; its height must not depend on a result, or the map would change its size with it. */
  metrics?: ReactNode;
  stage: ReactNode;
  settings: ReactNode;
  results: ReactNode;
}) {
  return (
    <div className="frame">
      <div className="frame-main">
        <header className="frame-head">
          <div className="frame-title">
            <h1>{title}</h1>
            <span className="note">{about}</span>
          </div>
          {search}
        </header>
        {metrics}
        <div className="frame-stage">{stage}</div>
      </div>
      <aside className="side" aria-label="Settings and results">
        <div className="side-parts">
          <div className="side-settings">{settings}</div>
          <div className="side-results">{results}</div>
        </div>
      </aside>
    </div>
  );
}

/** The views of the main part. Only one is on screen; the search, settings and results stay. */
export function ViewTabs<V extends string>({
  views,
  view,
  onView,
}: {
  views: readonly { view: V; name: string }[];
  view: V;
  onView: (view: V) => void;
}) {
  return (
    <div className="view-tabs" role="group" aria-label="View">
      {views.map((v) => (
        <button key={v.view} type="button" aria-pressed={v.view === view} onClick={() => onView(v.view)}>
          {v.name}
        </button>
      ))}
    </div>
  );
}
