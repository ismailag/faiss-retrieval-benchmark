import type { ReactNode } from "react";
import { About } from "../../About";
import type { SearchResponse } from "../../api";
import { scene } from "../../theme";
import { type Toggle, ordinal } from "./encoding";

/**
 * The legend of a map, for the projection and for the comparison. Its icons are the shapes on the
 * map, and each result class can be hidden. Next to the title of the map, one line says what the
 * coordinates are; it opens what they and the search region mean.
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
      <circle cx={8} cy={8} r={5.5} fill="none" stroke={scene.query} strokeWidth={1} opacity={0.9} />
      <circle cx={8} cy={8} r={2.2} fill={scene.query} />
    </Icon>
  ),
  vector: (
    <Icon>
      <circle cx={8} cy={8} r={2.4} fill={scene.vector} opacity={0.9} />
    </Icon>
  ),
  scanned: (
    <Icon>
      <circle cx={8} cy={8} r={2.4} fill={scene.vectorScanned} />
    </Icon>
  ),
  correct: (color: string) => (
    <Icon>
      <circle cx={8} cy={8} r={3.6} fill={color} />
    </Icon>
  ),
  missed: (color: string) => (
    <Icon>
      <circle cx={8} cy={8} r={3.6} fill="none" stroke={color} strokeWidth={1.5} />
    </Icon>
  ),
  approxOnly: (color: string) => (
    <Icon>
      <rect x={5} y={5} width={6} height={6} transform="rotate(45 8 8)" fill={color} />
    </Icon>
  ),
  sphere: (
    <Icon>
      <circle cx={8} cy={8} r={6} fill={scene.sphere} fillOpacity={0.1} stroke={scene.sphere} strokeWidth={1} />
    </Icon>
  ),
  cells: (
    <Icon>
      <rect x={4.5} y={4.5} width={7} height={7} fill="none" stroke={scene.centroid} strokeWidth={1.2} />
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
  /** A stored dataset's map, which has no search region. */
  onMap: boolean;
  /** Set on the projection: what the colors of its dots mean, or false while nobody knows. The marks
   * that only the comparison has are not named then. */
  scale?: ReactNode;
  /** The colors of the results say something else than their class, so their icons are gray. */
  shapesOnly?: boolean;
}

/** A stored dataset's map: what it draws and how much of each neighborhood it keeps. */
export interface MapInfo {
  datasetDim: number;
  /** Vectors drawn: a seeded sample of the searched ones. */
  nPoints: number;
  /** Vectors that a search reads: all of the dataset, or a sample above the server's limit. */
  nSearched: number;
  /** The source's vectors in the dataset. */
  nStored: number;
  /** Sampled vectors the quality is measured over. */
  qualityQueries: number;
  quality: readonly { k: number; recall: number; trustworthiness: number; continuity: number }[];
  /** The query is a typed question, not a spot on the map. */
  asked?: boolean;
}

const count = (n: number) => n.toLocaleString("en-US");

const partOf = (n: number, all: number) =>
  n >= all ? `all ${count(n)}` : `${count(n)} of ${count(all)} (${((100 * n) / all).toPrecision(2)}%)`;

/** One number of a stored dataset's map, with what it means in its hint. */
export interface MapStat {
  label: string;
  value: string;
  hint: string;
}

/**
 * The numbers shown under the legend for a stored dataset: how much of the dataset the search
 * reads and the map draws, how much of each neighborhood the map keeps (at k 10), and with
 * `clicked`, how many of this query's true neighbors lie near the spot.
 */
export function mapStats(map: MapInfo, clicked?: { k: number; mapRecall: number }): MapStat[] {
  const dim = `${map.datasetDim}-D`;
  const allSearched = map.nSearched >= map.nStored;
  const stats: MapStat[] = [
    {
      label: "Searched",
      value: partOf(map.nSearched, map.nStored),
      hint: allSearched
        ? "Every search reads all vectors of the dataset, also those without a dot on the map."
        : `The dataset is above the search limit, so every search reads the same seeded sample. The other ${count(map.nStored - map.nSearched)} vectors are never found.`,
    },
    {
      label: "Drawn",
      value: partOf(map.nPoints, map.nStored),
      hint:
        map.nPoints >= map.nSearched
          ? "The map has a dot for every searched vector."
          : "The map draws a seeded sample. A result without a dot is marked about where the map would put it.",
    },
  ];
  const at10 = map.quality.find((q) => q.k === 10);
  if (at10) {
    stats.push(
      {
        label: "Neighbors kept@10",
        value: `${Math.round(at10.recall * 100)}%`,
        hint:
          `Over ${count(map.qualityQueries)} sampled vectors: the share of a vector's 10 nearest ` +
          `neighbors in ${dim} that are also among its 10 nearest dots.`,
      },
      {
        label: "Trustworthiness@10",
        value: at10.trustworthiness.toFixed(2),
        hint: `From 0 to 1. 1 means no dot near on the map is far in ${dim}.`,
      },
      {
        label: "Continuity@10",
        value: at10.continuity.toFixed(2),
        hint: `From 0 to 1. 1 means no true neighbor is drawn far away.`,
      },
    );
  }
  if (clicked) {
    stats.push({
      label: "This query",
      value: `${Math.round(clicked.mapRecall * clicked.k)} of ${clicked.k} near the spot`,
      hint: `How many of this query's ${clicked.k} true neighbors are among the ${clicked.k} dots nearest the spot.`,
    });
  }
  return stats;
}

/** Under the numbers for a stored dataset: what the map is, and what the search and query are. */
export function mapNote(map: MapInfo): string {
  const dim = map.datasetDim;
  const query = map.asked
    ? "The query is your question's own vector; the map shows only about where it lies."
    : "The query is the average of the vectors of the 5 dots nearest to it, nearer dots counting " +
      "more: a guess at what lies there. The search from it is exact.";
  return (
    `A t-SNE map of the ${dim}-D vectors: near on the map often means near in ${dim}-D, but not ` +
    `always, and the axes have no units. The search runs in all ${dim} dimensions with cosine ` +
    `similarity. ${query}`
  );
}

/** What the coordinates are, in one line: a map says at once how much of the neighborhoods it keeps. */
export function coordinates(dim: 2 | 3, map?: MapInfo): string {
  if (!map) return `${dim}-D points, Euclidean distance`;
  const kept = map.quality.find((q) => q.k === 10)?.recall;
  return kept === undefined ? "t-SNE map" : `t-SNE map · keeps ${Math.round(kept * 100)}% of the 10 nearest neighbors`;
}

/** How the mouse moves the view and the query. */
export function gestures(dim: 2 | 3, onMap: boolean): string {
  if (dim === 2) {
    return "Drag to pan · scroll to zoom · drag the query to move it · click anywhere to search from that spot";
  }
  const dot = onMap ? "click a dot to search from its spot" : "click a point to search from it";
  return `Drag to rotate · scroll to zoom · right-drag to pan · drag the query to move it (Shift: up and down) · ${dot}`;
}

/** How the mouse moves the projection, and what a click does there. */
export function inspecting(dim: 2 | 3): string {
  const moves = dim === 3 ? "Drag to rotate · scroll to zoom · right-drag to pan" : "Drag to pan · scroll to zoom";
  return `${moves} · click a dot to inspect it or to search from it · in Compare, a click searches at once`;
}

/** Next to the title of a map: what it shows in one line, which opens the rest. */
export function MapAbout({
  dim,
  result,
  method,
  map,
  how,
}: {
  dim: 2 | 3;
  result: SearchResponse | undefined;
  /** How the approximate index searches, in one sentence. */
  method: string;
  /** Set for a stored dataset: the view is a t-SNE map, not the vectors themselves. */
  map?: MapInfo;
  /** What the mouse does. */
  how: string;
}) {
  const region = dim === 3 ? "sphere" : "circle";
  const radius = result?.exact.scores[result.exact.scores.length - 1];
  return (
    <About title={coordinates(dim, map)}>
      {map ? (
        <>
          <dl className="map-stats" aria-label="How well the map keeps neighborhoods">
            {mapStats(
              map,
              result && result.map_recall !== null ? { k: result.k, mapRecall: result.map_recall } : undefined,
            ).map((stat) => (
              <div key={stat.label} className="map-stat">
                <dt>{stat.label}</dt>
                <dd>{stat.value}</dd>
                <dd className="note">{stat.hint}</dd>
              </div>
            ))}
          </dl>
          <p>
            {mapNote(map)} {method}
          </p>
        </>
      ) : (
        <p>
          The coordinates are the {dim}-D vectors themselves, not a projection; distances are Euclidean. The {region}{" "}
          reaches the {result ? ordinal(result.k) : "k-th"} true neighbor
          {radius !== undefined && ` (distance ${radius.toFixed(4)})`}, the same in both views: every true neighbor,
          found or missed, lies within it; an approximate-only result lies on or outside it. {method}
        </p>
      )}
      <p>{how}</p>
    </About>
  );
}

export function Legend({ dim, result, approx, hidden, onToggle, onMap, scale, shapesOnly }: LegendProps) {
  const compare = scale === undefined;
  const icon = (category: "correct" | "missed" | "approxOnly") =>
    ICONS[category](shapesOnly ? scene.ink2 : scene[category]);
  const cells = approx === "ivf" && compare;
  const items: Item[] = [
    { icon: ICONS.query, label: "Query" },
    ...(compare ? [{ icon: ICONS.vector, label: "Vector" }] : []),
    ...(cells ? [{ icon: ICONS.scanned, label: "In a scanned cell" }] : []),
    { icon: icon("correct"), label: "Found", count: result?.matched_ids.length, toggle: "correct" },
    { icon: icon("missed"), label: "Missed", count: result?.missed_ids.length, toggle: "missed" },
    { icon: icon("approxOnly"), label: "Approximate only", count: result?.incorrect_ids.length, toggle: "approxOnly" },
    ...(onMap ? [] : [{ icon: ICONS.sphere, label: `Search ${dim === 3 ? "sphere" : "circle"}`, toggle: "sphere" as const }]),
    ...(cells ? [{ icon: ICONS.cells, label: "Cell center", toggle: "cells" as const }] : []),
  ];
  return (
    <ul className="legend" aria-label="Legend; result classes can be hidden">
      {items.map((item) => (
        <li key={item.label}>
          {item.toggle ? (
            <button
              type="button"
              className="legend-item"
              aria-pressed={!hidden.has(item.toggle)}
              title={`${hidden.has(item.toggle) ? "Show" : "Hide"} on the map`}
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
      {scale && <li>{scale}</li>}
    </ul>
  );
}
