import { Fragment, type ReactNode } from "react";
import type { Passage } from "../../api";
import { auroraGradient, scene } from "../../theme";
import { Skeleton } from "../../waiting";
import { percent } from "./ScaleLegend";
import type { Group, Neighbor } from "./scores";

/**
 * One vector: how much of its neighborhood the map keeps at k, and which neighbors it keeps, draws
 * too far away, or wrongly draws near. The icons are the marks the view draws. A dataset stored
 * with text also shows what each vector is about.
 */

const GROUPS: { group: Group; name: string; about: (dim: number) => string; icon: ReactNode }[] = [
  {
    group: "preserved",
    name: "Preserved",
    about: (dim) => `near in ${dim}-D and on the map`,
    icon: <circle cx={8} cy={8} r={4.8} fill="none" stroke={scene.ink} strokeWidth={1} />,
  },
  {
    group: "displaced",
    name: "Displaced",
    about: (dim) => `near in ${dim}-D, drawn farther away`,
    icon: <circle cx={8} cy={8} r={4.2} fill="none" stroke={scene.missed} strokeWidth={2} />,
  },
  {
    group: "false",
    name: "False",
    about: (dim) => `near on the map, farther in ${dim}-D`,
    icon: (
      <rect x={4.4} y={4.4} width={7.2} height={7.2} transform="rotate(45 8 8)" fill="none" stroke={scene.approxOnly} strokeWidth={1.5} />
    ),
  },
];

const count = (n: number) => n.toLocaleString("en-US");

export function Inspector({
  row,
  idOf,
  k,
  recall,
  datasetDim,
  passage,
  neighbors,
  error,
  hidden,
  onToggle,
  onSelect,
  onSearch,
}: {
  /** The inspected dot. */
  row: number;
  /** The id of a dot in a search result: the same vector must have one name in both modes. */
  idOf: (dot: number) => number;
  k: number;
  /** The vector's own recall@k, never smoothed. */
  recall: number;
  datasetDim: number;
  /** The text behind the vector; null for a dataset stored without text. */
  passage: Passage | null | undefined;
  /** Missing until the server has answered. */
  neighbors: readonly Neighbor[] | undefined;
  error: string | undefined;
  hidden: ReadonlySet<Group>;
  onToggle: (group: Group) => void;
  /** Inspect another vector, or none. */
  onSelect: (row: number | null) => void;
  /** Search from the inspected dot. */
  onSearch: () => void;
}) {
  return (
    <aside className="inspector" aria-label={`Vector ${idOf(row)}`}>
      <header>
        <h3>id {idOf(row)}</h3>
        <button type="button" onClick={() => onSelect(null)} aria-label="Close" title="Close (Escape)">
          ×
        </button>
      </header>
      <p className="inspector-recall">
        {/* A slice of the scale, so the chip has exactly the color of the vector's raw score. */}
        <i style={{ backgroundImage: auroraGradient, backgroundPosition: `${recall * 100}% 0` }} />
        {percent(recall)}
        <small>
          recall@{k} · keeps {Math.round(recall * k)} of {k}
        </small>
      </p>
      <button type="button" className="button" onClick={onSearch}>
        Search from this dot
      </button>
      {passage && (
        <section>
          <small>source id {passage.id}</small>
          {passage.text ? (
            // Scrollable with the keyboard too: a long text does not push the neighbors away.
            <p className="inspector-text" tabIndex={0}>
              {passage.text}
            </p>
          ) : (
            <p className="note">This vector has no text in the source.</p>
          )}
        </section>
      )}
      {error && !neighbors && <p className="note">The neighbors could not be loaded: {error}</p>}
      {!error && !neighbors && <Skeleton rows={4} message="Loading the neighbors…" />}
      {neighbors &&
        GROUPS.map(({ group, name, about, icon }) => {
          const members = neighbors.filter((n) => n.group === group);
          const shown = !hidden.has(group);
          return (
            <section key={group}>
              <button
                type="button"
                className="legend-item inspector-group"
                aria-pressed={shown}
                title={`${shown ? "Hide" : "Show"} on the map`}
                onClick={() => onToggle(group)}
              >
                <svg className="legend-icon" viewBox="0 0 16 16" aria-hidden="true">
                  {icon}
                </svg>
                <span>{name}</span>
                <span className="legend-count">{members.length}</span>
              </button>
              <small>{about(datasetDim)}</small>
              {shown && members.length > 0 && (
                <table>
                  <thead>
                    <tr>
                      <th>id</th>
                      <th title={`Rank among the vectors, in ${datasetDim}-D`}>true rank</th>
                      <th title="Rank among the dots">map rank</th>
                      <th title={`Cosine similarity in ${datasetDim}-D`}>cosine</th>
                    </tr>
                  </thead>
                  <tbody>
                    {members.map((n) => (
                      <Fragment key={n.id}>
                        <tr>
                          <td>
                            <button type="button" onClick={() => onSelect(n.id)} title="Inspect this vector">
                              {idOf(n.id)}
                            </button>
                          </td>
                          <td>{count(n.spaceRank)}</td>
                          <td>{count(n.mapRank)}</td>
                          <td>{n.similarity.toFixed(2)}</td>
                        </tr>
                        {n.excerpt && (
                          <tr className="inspector-excerpt">
                            <td colSpan={4} title={n.excerpt}>
                              {n.excerpt}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              )}
            </section>
          );
        })}
    </aside>
  );
}
