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
  /** Set for a stored dataset: the view is a t-SNE map, not the vectors themselves. */
  map?: MapInfo;
}

/** A stored dataset's map: what it draws and how much of each neighborhood it keeps. */
export interface MapInfo {
  datasetDim: number;
  /** Vectors drawn: the seeded sample the search runs on. */
  nPoints: number;
  datasetNBase: number;
  /** Sampled vectors the quality is measured over. */
  qualityQueries: number;
  quality: readonly { k: number; recall: number; trustworthiness: number; continuity: number }[];
}

const count = (n: number) => n.toLocaleString("en-US");

function coverage(map: MapInfo): string {
  if (map.nPoints >= map.datasetNBase) return `It draws all ${count(map.nPoints)} vectors of the dataset. `;
  const share = ((100 * map.nPoints) / map.datasetNBase).toPrecision(2);
  return (
    `It draws ${count(map.nPoints)} of the dataset's ${count(map.datasetNBase)} vectors (${share}%); ` +
    `the search runs on these ${count(map.nPoints)} only. `
  );
}

function kept(map: MapInfo): string {
  const at10 = map.quality.find((q) => q.k === 10);
  if (!at10) return "";
  return (
    `Over ${count(map.qualityQueries)} of them, ${Math.round(at10.recall * 100)}% of a vector's 10 ` +
    `nearest neighbors are also among its 10 nearest dots (recall@10); trustworthiness@10 is ` +
    `${at10.trustworthiness.toFixed(2)} and continuity@10 ${at10.continuity.toFixed(2)} (1 would mean ` +
    "that no dot near on the map is far in truth, and that no true neighbor is drawn far). "
  );
}

/**
 * Under the legend for a stored dataset: what the map draws, what it keeps and what it does not
 * show; with `clicked`, how many of this query's true neighbors lie near the spot.
 */
export function mapNote(map: MapInfo, clicked?: { k: number; mapRecall: number }): string {
  const own = clicked
    ? `For this query, ${Math.round(clicked.mapRecall * clicked.k)} of its ${clicked.k} true neighbors ` +
      `are among the ${clicked.k} dots nearest the spot. `
    : "";
  return (
    `This is a t-SNE map of the normalized ${map.datasetDim}-D vectors: it places vectors that are ` +
    `near each other in all ${map.datasetDim} dimensions near each other where it can. ` +
    coverage(map) +
    kept(map) +
    own +
    "Nearness on the map is a hint, and its axes have no units. The search runs in " +
    `all ${map.datasetDim} dimensions with cosine similarity over the sampled vectors. The query is ` +
    `the spot you pick on the map. Its ${map.datasetDim}-D vector is the average of the vectors of ` +
    "the 5 dots nearest to it, nearer dots counting more: a guess at what lies there, not a real " +
    "vector. On 3,000 GloVe-100 vectors, such a guess shares about 23–28% of a real query's 10 " +
    "nearest neighbors. The search from it is exact."
  );
}

export function Legend({ dim, result, approx, hidden, onToggle, method, map }: LegendProps) {
  const region = dim === 3 ? "sphere" : "circle";
  const radius = result?.exact.scores[result.exact.scores.length - 1];
  const items: Item[] = [
    { icon: ICONS.query, label: "Query" },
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
          {mapNote(
            map,
            result && result.map_recall !== null ? { k: result.k, mapRecall: result.map_recall } : undefined,
          )}{" "}
          {method}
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
