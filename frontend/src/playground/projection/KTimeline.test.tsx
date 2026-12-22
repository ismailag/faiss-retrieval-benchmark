import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { KTimeline } from "./KTimeline";
import { type Scores, kStops } from "./scores";

const SCORES: Scores = {
  n: 101,
  kMax: 4,
  kept: new Uint8Array(101 * 4),
  nearest: new Uint16Array(101),
  dots: 1,
  meanRecall: [0.5, 0.4, 0.3, 0.2],
};

function timeline(stop: number, playing = false): string {
  return renderToStaticMarkup(
    <KTimeline
      scores={SCORES}
      stops={kStops(4)}
      stop={stop}
      onK={() => {}}
      playing={playing}
      onPlay={() => {}}
    />,
  );
}

describe("k timeline", () => {
  it("shows k with the mean recall and the recall of a random map", () => {
    const html = timeline(2);
    expect(html).toMatch(/<output[^>]*>3</);
    expect(html).toContain("mean recall 30.0%");
    expect(html).toContain("random map 3.0%");
    expect(html).toContain('aria-valuetext="K 3, mean recall 30.0%"');
  });

  it("puts the marker over the slider's stop, on the curve", () => {
    const html = timeline(3);
    const [, curve = ""] = /class="timeline-mean" points="([^"]+)"/.exec(html) ?? [];
    const [x, y] = (curve.split(" ")[3] ?? "").split(",").map(Number);
    expect(x).toBe(100);
    expect(html).toContain(`class="timeline-dot" style="left:100%;top:${y}%"`);
    expect(html).toMatch(/type="range"[^>]*max="3"[^>]*value="3"/);
  });

  it("draws the selected vector's own recall next to the mean", () => {
    const kept = new Uint8Array(101 * 4);
    kept.set([1, 2, 2, 3], 7 * 4);
    const html = renderToStaticMarkup(
      <KTimeline
        scores={{ ...SCORES, kept }}
        stops={kStops(4)}
        stop={3}
        onK={() => {}}
        selected={7}
        playing={false}
        onPlay={() => {}}
      />,
    );
    expect(html).toContain('class="timeline-own"');
    expect(html.replace(/<[^>]+>/g, "")).toContain("id 7 75.0%");
    expect(timeline(3)).not.toContain("timeline-own");
  });

  it("offers pause while it plays, and play otherwise", () => {
    expect(timeline(0, true)).toContain('aria-label="Pause"');
    expect(timeline(0, false)).toContain('aria-label="Play through k"');
  });
});
