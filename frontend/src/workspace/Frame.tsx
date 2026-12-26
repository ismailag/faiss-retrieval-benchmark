import type { ReactNode } from "react";

/**
 * The workspace: the search, its numbers and the map in the main part, the settings over the results
 * next to it. It fills the window. The map takes the space that is left, and the settings and the
 * results scroll on their own, so the map stays in sight.
 */
export function Frame({
  title,
  search,
  metrics,
  stage,
  settings,
  results,
}: {
  /** The name of the page, for screen readers: the eye finds it in the bar above. */
  title: string;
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
        <h1 className="hidden-label">{title}</h1>
        <div className="frame-top">
          {search}
          {metrics}
        </div>
        <div className="frame-stage">{stage}</div>
      </div>
      <aside className="side" aria-label="Settings and results">
        <div className="side-settings">{settings}</div>
        <div className="side-results">{results}</div>
      </aside>
    </div>
  );
}

/** The title of what the main part shows, a line about it, and on the right what changes the view. */
export function StageHead({ title, about, children }: { title: string; about?: ReactNode; children?: ReactNode }) {
  return (
    <header className="stage-head">
      <h2>{title}</h2>
      {about}
      <div className="stage-switches">{children}</div>
    </header>
  );
}

/** The views of the main part. Only one is on screen; the search, settings and results stay. */
export function ViewSwitch<V extends string>({
  views,
  view,
  onView,
}: {
  views: readonly { view: V; name: string }[];
  /** The view on screen; it can be one that is opened elsewhere on the page. */
  view: string;
  onView: (view: V) => void;
}) {
  return (
    <div className="segmented" role="group" aria-label="View">
      {views.map((v) => (
        <button key={v.view} type="button" aria-pressed={v.view === view} onClick={() => onView(v.view)}>
          {v.name}
        </button>
      ))}
    </div>
  );
}
