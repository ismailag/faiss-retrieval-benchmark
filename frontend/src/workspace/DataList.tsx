import type { StoredDataset } from "../api";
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

/** The user's datasets. A public one belongs to the Learn page. */
export function DataList({ datasets }: { datasets: readonly StoredDataset[] }) {
  return (
    <div className="stack narrow">
      <header className="page-head">
        <h1>Your data</h1>
      </header>
      {datasets.length === 0 ? (
        <section className="card empty">
          <h2>No data yet</h2>
          <p className="note">
            Copy the vectors of your Qdrant collection or S3 Vectors index to this computer. Then ask questions, see
            which texts a fast search loses, and find the settings that lose none.
          </p>
        </section>
      ) : (
        <ul className="datasets">
          {datasets.map((dataset) => (
            <li key={dataset.name} className="card">
              <div>
                <a className="dataset-name" href={hashOf({ page: "data", dataset: dataset.name })}>
                  {dataset.name}
                </a>
                <p className="note">
                  {count(dataset.n_vectors)} vectors · {count(dataset.dim)} dimensions
                </p>
                <p className="note">{readiness(dataset)}</p>
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
