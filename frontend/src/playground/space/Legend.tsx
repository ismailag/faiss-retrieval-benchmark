import type { ReactNode } from "react";
import type { SearchResponse } from "../../api";
import { palette } from "../../theme";
import { type Toggle, ordinal } from "./encoding";

/**
 * The legend both views share. Its icons are the shapes the views draw, and each result class
 * can be hidden in both views. Under it, one line says what the coordinates and the search
 * region mean.
 */

function Icon({ children }: { children: ReactNode }) {
  return (
    <svg className="legend-icon" viewBox="0 0 16 16" aria-hidden="true">
      {children}
    </svg>
  );
}

const ICONS = {
  query: (
    <Icon>
      <circle cx={8} cy={8} r={5.5} fill="none" stroke={palette.query} strokeWidth={1} opacity={0.9} />
      <circle cx={8} cy={8} r={2.2} fill={palette.query} />
    </Icon>
  ),
  queryOption: (
    <Icon>
      <circle cx={8} cy={8} r={3.6} fill="none" stroke={palette.query} strokeWidth={1.5} opacity={0.6} />
    </Icon>
  ),
  vector: (
    <Icon>
      <circle cx={8} cy={8} r={2.4} fill={palette.vector} opacity={0.9} />
    </Icon>
  ),
  scanned: (
    <Icon>
      <circle cx={8} cy={8} r={2.4} fill={palette.vectorScanned} />
    </Icon>
  ),
  correct: (
    <Icon>
      <circle cx={8} cy={8} r={3.6} fill={palette.correct} />
    </Icon>
  ),
  missed: (
    <Icon>
      <circle cx={8} cy={8} r={3.6} fill="none" stroke={palette.missed} strokeWidth={1.5} />
    </Icon>
  ),
  approxOnly: (
    <Icon>
      <rect x={5} y={5} width={6} height={6} transform="rotate(45 8 8)" fill={palette.approxOnly} />
    </Icon>
  ),
  sphere: (
    <Icon>
      <circle cx={8} cy={8} r={6} fill={palette.sphere} fillOpacity={0.1} stroke={palette.sphere} strokeWidth={1} />
    </Icon>
  ),
  cells: (
    <Icon>
      <rect x={4.5} y={4.5} width={7} height={7} fill="none" stroke={palette.centroid} strokeWidth={1.2} />
    </Icon>
  ),
} as const;

interface Item {
  icon: ReactNode;
  label: string;
  count?: number;
  toggle?: Toggle;
}

export interface LegendProps {
  dim: 2 | 3;
  result: SearchResponse | undefined;
  /** The approximate index the views compare against exact search. */
  approx: "hnsw" | "ivf";
  hidden: ReadonlySet<Toggle>;
  onToggle: (toggle: Toggle) => void;
  /** How the approximate index searches, in one sentence. */
  method: string;
  /** Set for a stored dataset: the view is a PCA map, not the vectors themselves. */
  map?: { datasetDim: number; explained: number[] };
}

/** Under the legend for a stored dataset: what the map keeps and what it does not show. */
export function mapNote(dim: 2 | 3, map: { datasetDim: number; explained: number[] }): string {
  const kept = map.explained.reduce((sum, share) => sum + share, 0);
  return (
    `The map is a ${dim}-D PCA projection of the normalized ${map.datasetDim}-D vectors; its axes keep ` +
    `${(kept * 100).toFixed(1)}% of their variance. The search runs in all ${map.datasetDim} dimensions ` +
    "with cosine similarity over the sampled vectors, so a true neighbor can lie far from the query on " +
    "the map. Rings are queries you can pick: the dataset's own query vectors, kept apart from the " +
    "vectors that are searched. Click one to search from it."
  );
}

export function Legend({ dim, result, approx, hidden, onToggle, method, map }: LegendProps) {
  const region = dim === 3 ? "sphere" : "circle";
  const radius = result?.exact.scores[result.exact.scores.length - 1];
  const items: Item[] = [
    { icon: ICONS.query, label: "Query" },
    ...(map ? [{ icon: ICONS.queryOption, label: "Query you can pick", toggle: "queries" as const }] : []),
    { icon: ICONS.vector, label: "Vector" },
    ...(approx === "ivf" ? [{ icon: ICONS.scanned, label: "In a scanned cell" }] : []),
    { icon: ICONS.correct, label: "Correct match", count: result?.matched_ids.length, toggle: "correct" },
    { icon: ICONS.missed, label: "Missed neighbor", count: result?.missed_ids.length, toggle: "missed" },
    {
      icon: ICONS.approxOnly,
      label: "Approximate only",
      count: result?.incorrect_ids.length,
      toggle: "approxOnly",
    },
    ...(map ? [] : [{ icon: ICONS.sphere, label: `Search ${region}`, toggle: "sphere" as const }]),
    ...(approx === "ivf" ? [{ icon: ICONS.cells, label: "Cell center", toggle: "cells" as const }] : []),
  ];
  return (
    <div className="legend">
      <ul className="legend-items" aria-label="Legend; result classes can be hidden">
        {items.map((item) => (
          <li key={item.label}>
            {item.toggle ? (
              <button
                type="button"
                className="legend-item"
                aria-pressed={!hidden.has(item.toggle)}
                title={`${hidden.has(item.toggle) ? "Show" : "Hide"} in both views`}
                onClick={() => item.toggle && onToggle(item.toggle)}
              >
                {item.icon}
                <span>{item.label}</span>
                {item.count !== undefined && <span className="legend-count">{item.count}</span>}
              </button>
            ) : (
              <span className="legend-item">
                {item.icon}
                <span>{item.label}</span>
              </span>
            )}
          </li>
        ))}
      </ul>
      {map ? (
        <p className="legend-note">
          {mapNote(dim, map)} {method}
        </p>
      ) : (
        <p className="legend-note">
          The coordinates are the {dim}-D vectors themselves, not a projection; distances are Euclidean.
          The {region} reaches the {result ? ordinal(result.k) : "k-th"} true neighbor
          {radius !== undefined && ` (distance ${radius.toFixed(4)})`}, the same in both views: every
          true neighbor, correct or missed, lies within it; an approximate-only result lies on or
          outside it. {method}
        </p>
      )}
    </div>
  );
}
