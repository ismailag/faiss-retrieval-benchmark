import { Waiting } from "../../waiting";
import { TITLES } from "./encoding";

/**
 * The vector space's frame while its points, its t-SNE map or three.js load: both views with
 * faint placeholder dots under a slow sweep, and in the middle what is loading and for how long.
 * It imports nothing from three.js, so it can show before three.js arrives.
 */
export function SpaceSkeleton({
  message,
  single = false,
}: {
  message: string;
  /** One view, as in the projection, and not two side by side. */
  single?: boolean;
}) {
  return (
    <section className="space space-skeleton" aria-label="Vector space" aria-busy="true">
      <div className="space-stage" data-views={single ? 1 : 2}>
        <p className="space-redrawing" role="status">
          <Waiting>{message}</Waiting>
        </p>
        {(single ? [null] : [TITLES.exact, TITLES.approx]).map((title) => (
          <div key={title} className="space-view skeleton-view">
            <div className="skeleton-cloud" aria-hidden="true" />
            {title && (
              <div className="space-view-head">
                <h3>{title}</h3>
              </div>
            )}
          </div>
        ))}
      </div>
      <footer className="space-foot" aria-hidden="true">
        <span className="skeleton-bar" />
        <span className="skeleton-bar" />
      </footer>
    </section>
  );
}
