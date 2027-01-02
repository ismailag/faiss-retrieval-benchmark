import { auroraGradient } from "../../theme";
import type { Distribution } from "./scores";

/**
 * The color scale, always from 0 to 100%, with the vectors' raw recall@k over it: how many
 * vectors have each color.
 */

const WORDS = ["Poor", "Moderate", "Good", "Excellent"];
const PLOT = { width: 260, height: 34 };

export function percent(share: number, digits = 0): string {
  return `${(share * 100).toFixed(digits)}%`;
}

/** The scale in short, for the legend: what a dot's color says. It opens the numbers of the map. */
export function ScaleKey({ k, open, onOpen }: { k: number; open: boolean; onOpen: (open: boolean) => void }) {
  return (
    <button
      type="button"
      className="legend-item scale-key"
      aria-expanded={open}
      title={`The color of a dot: the share of its ${k} nearest neighbors that are near it on the map. Click for the numbers.`}
      onClick={() => onOpen(!open)}
    >
      <span>Map quality</span>
      <span className="legend-count">0%</span>
      <i style={{ background: auroraGradient }} />
      <span className="legend-count">100%</span>
    </button>
  );
}

/** The same scale while the marks show the relevance of the results. */
export function RelevanceKey() {
  return (
    <span
      className="legend-item scale-key"
      title="The color of a mark: the predicted relevance of this chunk to your question. Only the chunks that a search returned are rated, so the dots are gray."
    >
      <span>Relevance</span>
      <span className="legend-count">0</span>
      <i style={{ background: auroraGradient }} />
      <span className="legend-count">1</span>
    </span>
  );
}

export function ScaleLegend({
  k,
  distribution,
  mean,
  smoothDots,
  smoothed,
  onSmooth,
}: {
  k: number;
  distribution: Distribution | undefined;
  /** Mean recall@k over every vector. */
  mean: number | undefined;
  /** Nearest dots a smoothed color averages over, besides the dot itself. */
  smoothDots: number;
  smoothed: boolean;
  onSmooth: (smoothed: boolean) => void;
}) {
  const highest = Math.max(1, ...(distribution?.bars.map((bar) => bar.height) ?? []));
  return (
    <div className="scale">
      <div className="scale-head">
        <span>Neighbors kept @{k}</span>
        <button
          type="button"
          className="scale-smooth"
          aria-pressed={smoothed}
          title={`Color each dot by the mean over itself and its ${smoothDots} nearest dots. The numbers do not change.`}
          onClick={() => onSmooth(!smoothed)}
        >
          Smooth colors
        </button>
      </div>
      <svg
        className="scale-plot"
        viewBox={`0 0 ${PLOT.width} ${PLOT.height}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`Distribution of the vectors' recall@${k}`}
      >
        {distribution?.bars.map((bar) => {
          const height = (bar.height / highest) * PLOT.height;
          return (
            <rect
              key={bar.from}
              x={bar.from * PLOT.width + 0.4}
              y={PLOT.height - height}
              width={Math.max(0.6, (bar.to - bar.from) * PLOT.width - 0.8)}
              height={height}
            >
              <title>{`${bar.vectors} vectors`}</title>
            </rect>
          );
        })}
      </svg>
      <div className="scale-bar" style={{ background: auroraGradient }}>
        {mean !== undefined && (
          <span className="scale-mean" style={{ left: percent(mean, 1) }} title={`Mean ${percent(mean, 1)}`} />
        )}
      </div>
      <div className="scale-ticks" aria-hidden="true">
        {[0, 25, 50, 75, 100].map((tick) => (
          <span key={tick}>{tick}%</span>
        ))}
      </div>
      <div className="scale-words">
        {WORDS.map((word) => (
          <span key={word}>{word}</span>
        ))}
      </div>
      {smoothed && (
        <p className="scale-note" role="note">
          Colors smoothed over each dot and its {smoothDots} nearest dots. All numbers and bars stay raw.
        </p>
      )}
    </div>
  );
}
