import type { ReactNode } from "react";
import { Waiting } from "../../waiting";
import { TITLES } from "./encoding";

/**
 * The vector space's frame while its points, its t-SNE map or three.js load: both views with
 * faint placeholder dots under a slow sweep, and in the middle what is loading and for how long.
 * It imports nothing from three.js, so it can show before three.js arrives.
 */
export function SpaceSkeleton({
  message,
  titles = [TITLES.exact, TITLES.approx],
  head,
}: {
  message: string;
  /** One view per title, side by side. */
  titles?: readonly string[];
  /** In the toolbar, as in the view that comes. */
  head?: ReactNode;
}) {
  return (
    <section className="space space-skeleton" aria-label="Vector space" aria-busy="true">
      <header className="space-head">
        {head}
        <span className="skeleton-bar" aria-hidden="true" />
      </header>
      <div className="space-stage" data-views={titles.length}>
        <p className="space-redrawing" role="status">
          <Waiting>{message}</Waiting>
        </p>
        {titles.map((title) => (
          <div key={title} className="space-view skeleton-view">
            <div className="skeleton-cloud" aria-hidden="true" />
            <div className="space-view-head">
              <h3>{title}</h3>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
