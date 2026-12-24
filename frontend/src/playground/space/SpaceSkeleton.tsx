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
}: {
  message: string;
  /** One view per title, side by side. */
  titles?: readonly string[];
}) {
  return (
    <section className="space space-skeleton" aria-label="Vector space" aria-busy="true">
      <header className="space-head">
        <h2>Vector space</h2>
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
