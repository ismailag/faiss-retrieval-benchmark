import { percent } from "./ScaleLegend";
import { type Scores, chance } from "./scores";

/**
 * The k slider on top of what it moves along: the map's mean recall at every k, with the recall of
 * a random map, which grows with k, and that of the selected vector. Play visits every stop in turn.
 */

export const PLAY_STEP_MS = 260;
const LABELS = [1, 5, 10, 20, 30, 50, 100, 200];

const PlayIcon = () => (
  <svg width={14} height={14} viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
    <path d="M3.5 1.8v10.4L12 7z" />
  </svg>
);

const PauseIcon = () => (
  <svg width={14} height={14} viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
    <path d="M3 2h3v10H3zM8 2h3v10H8z" />
  </svg>
);

export function KTimeline({
  scores,
  stops,
  stop,
  onK,
  selected,
  playing,
  onPlay,
}: {
  scores: Scores;
  stops: readonly number[];
  /** Index of the current k in `stops`. */
  stop: number;
  onK: (k: number) => void;
  /** The selected vector, whose own recall is drawn too. */
  selected?: number;
  playing: boolean;
  onPlay: () => void;
}) {
  const k = stops[stop] ?? 1;
  const mean = (at: number) => scores.meanRecall[at - 1] ?? Number.NaN;
  const random = (at: number) => chance(scores.n, at);
  const own = (at: number) =>
    selected === undefined ? 0 : (scores.kept[selected * scores.kMax + at - 1] ?? 0) / at;
  const top = Math.max(...stops.map((at) => Math.max(mean(at), random(at), own(at)))) * 1.08 || 1;
  // Percent of the plot; the stops are evenly spaced, so the axis is not linear in k.
  const x = (index: number) => (stops.length > 1 ? (index / (stops.length - 1)) * 100 : 0);
  const y = (share: number) => 100 - (share / top) * 100;
  const line = (of: (at: number) => number) => stops.map((at, i) => `${x(i)},${y(of(at))}`).join(" ");
  return (
    <div className="timeline">
      <button
        type="button"
        className="timeline-play"
        onClick={onPlay}
        aria-label={playing ? "Pause" : "Play through k"}
        title={playing ? "Pause" : "Play: grow k step by step"}
      >
        {playing ? <PauseIcon /> : <PlayIcon />}
      </button>
      <div className="timeline-body">
        <div className="timeline-head">
          <label htmlFor="projection-k">
            Neighborhood size K <output htmlFor="projection-k">{k}</output>
          </label>
          <span className="timeline-key">
            <i className="timeline-key-mean" /> mean recall {percent(mean(k), 1)}
            <i className="timeline-key-random" /> random map {percent(random(k), 1)}
            {selected !== undefined && (
              <>
                <i className="timeline-key-own" /> id {selected} {percent(own(k), 1)}
              </>
            )}
          </span>
        </div>
        <div className="timeline-plot">
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <polyline className="timeline-random" points={line(random)} vectorEffect="non-scaling-stroke" />
            {selected !== undefined && (
              <polyline className="timeline-own" points={line(own)} vectorEffect="non-scaling-stroke" />
            )}
            <polyline className="timeline-mean" points={line(mean)} vectorEffect="non-scaling-stroke" />
          </svg>
          <span className="timeline-now" style={{ left: `${x(stop)}%` }} />
          <span className="timeline-dot" style={{ left: `${x(stop)}%`, top: `${y(mean(k))}%` }} />
        </div>
        <input
          id="projection-k"
          type="range"
          min={0}
          max={stops.length - 1}
          step={1}
          value={stop}
          aria-valuetext={`K ${k}, mean recall ${percent(mean(k), 1)}`}
          onChange={(event) => onK(stops[Number(event.target.value)] ?? 1)}
        />
        <div className="timeline-ticks" aria-hidden="true">
          {stops.map((at, i) =>
            LABELS.includes(at) ? (
              <span key={at} style={{ left: `${x(i)}%` }}>
                {at}
              </span>
            ) : null,
          )}
        </div>
      </div>
    </div>
  );
}
