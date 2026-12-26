import { useState } from "react";
import { type StoredDataset, api } from "../api";
import { hashOf } from "../route";

const count = (n: number) => n.toLocaleString("en-US");

/** What the user can do with a dataset, and where a question to it goes. */
export function readiness({ has_text, question_model }: StoredDataset): string {
  if (question_model) {
    return question_model.host === null
      ? "Takes questions. They stay on this computer."
      : `Takes questions. They go to ${question_model.host}.`;
  }
  return has_text ? "Takes no questions yet: set its question model." : "Holds no text: map and search settings only.";
}

/** Removes a dataset after a second click, and says what stays. */
function Remove({ name, onRemoved }: { name: string; onRemoved: () => void }) {
  const [state, setState] = useState<"idle" | "asked" | "removing">("idle");
  const [error, setError] = useState<string>();
  if (state === "idle") {
    return (
      <button type="button" className="button" aria-label={`Remove ${name}`} onClick={() => setState("asked")}>
        Remove
      </button>
    );
  }
  const remove = () => {
    setState("removing");
    api.removeDataset(name).then(onRemoved, (reason: unknown) => {
      setState("asked");
      setError(reason instanceof Error ? reason.message : String(reason));
    });
  };
  return (
    <div className="confirm" role="group" aria-label={`Remove ${name}?`}>
      <p>Delete the copy on this computer? Your database does not change.</p>
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
      <button type="button" className="button danger" disabled={state === "removing"} onClick={remove}>
        {state === "removing" ? "Deleting…" : "Delete the copy"}
      </button>
      <button type="button" className="button" disabled={state === "removing"} onClick={() => setState("idle")}>
        Keep it
      </button>
    </div>
  );
}

/** The user's datasets. A public one belongs to the Learn page. */
export function DataList({ datasets, onRemoved }: { datasets: readonly StoredDataset[]; onRemoved: () => void }) {
  const connect = (
    <a className="button primary" href={hashOf({ page: "connect" })}>
      Connect data
    </a>
  );
  return (
    <div className="sheet">
      <header className="page-head">
        <h1>Your data</h1>
        {datasets.length > 0 && connect}
      </header>
      {datasets.length === 0 ? (
        <section className="empty">
          <h2>No data yet</h2>
          <p className="note">
            Copy the vectors of your Qdrant collection or S3 Vectors index to this computer. Then ask questions, see
            which texts a fast search loses, and find better settings.
          </p>
          {connect}
          <p className="note">
            No data at hand? <a href={hashOf({ page: "learn", topic: "points" })}>Try made-up points</a>
          </p>
        </section>
      ) : (
        <table className="datasets">
          <thead>
            <tr>
              <th>Name</th>
              <th>Vectors</th>
              <th>Dimensions</th>
              <th className="text">Questions</th>
              <th aria-label="Remove" />
            </tr>
          </thead>
          <tbody>
            {datasets.map((dataset) => (
              <tr key={dataset.name}>
                <td className="text">
                  <a className="dataset-name" href={hashOf({ page: "data", dataset: dataset.name })}>
                    {dataset.name}
                  </a>
                </td>
                <td>{count(dataset.n_vectors)}</td>
                <td>{count(dataset.dim)}</td>
                <td className="text">{readiness(dataset)}</td>
                <td>
                  <Remove name={dataset.name} onRemoved={onRemoved} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
