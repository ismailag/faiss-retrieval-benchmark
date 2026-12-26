import { useEffect, useRef } from "react";
import { Waiting } from "../../waiting";
import { drawCloud } from "./cloud";
import { TITLES } from "./encoding";

/** At most about 60 pictures a second, also on a faster screen: the computer is busy with the map. */
const FRAME_MS = 15;

/** Dots in slow waves in the place of a view. Who asked for less movement gets one still picture. */
function Cloud() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const view = canvas.current;
    const pen = view?.getContext("2d");
    if (!view || !pen) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    let last = 0;
    const draw = (now: number) => {
      const scale = Math.min(2, window.devicePixelRatio);
      const [width, height] = [view.clientWidth, view.clientHeight];
      const [w, h] = [Math.round(width * scale), Math.round(height * scale)];
      // A new size clears the canvas, so it is set only when it changed.
      if (view.width !== w) view.width = w;
      if (view.height !== h) view.height = h;
      pen.setTransform(scale, 0, 0, scale, 0, 0);
      drawCloud(pen, width, height, now / 1_000);
      last = now;
    };
    const tick = (now: number) => {
      if (now - last >= FRAME_MS) draw(now);
      frame = requestAnimationFrame(tick);
    };
    const start = () => {
      cancelAnimationFrame(frame);
      draw(performance.now());
      if (!still.matches) frame = requestAnimationFrame(tick);
    };
    const resized = new ResizeObserver(() => draw(performance.now()));
    resized.observe(view);
    still.addEventListener("change", start);
    start();
    return () => {
      cancelAnimationFrame(frame);
      resized.disconnect();
      still.removeEventListener("change", start);
    };
  }, []);
  return <canvas ref={canvas} className="skeleton-cloud" aria-hidden="true" />;
}

/**
 * The vector space's frame while its points, its t-SNE map or three.js load: both views with
 * placeholder dots in slow waves, and in the middle what is loading and for how long.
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
            <Cloud />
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
