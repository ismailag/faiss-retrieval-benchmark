import type { ConfigResponse, StoredDataset } from "../api";
import { Dashboard } from "../dashboard/Dashboard";
import { Workspace } from "../workspace/Workspace";
import { type Route, datasetOf, hashOf } from "../route";
import type { Jobs } from "../workspace/jobs";
import { Points } from "./Points";

type LearnRoute = Extract<Route, { page: "learn" }>;

const TOPICS: { route: LearnRoute; name: string; about: string }[] = [
  {
    route: { page: "learn", topic: "points" },
    name: "Made-up points",
    about: "How a fast index misses neighbors, on seeded points in 2-D or 3-D.",
  },
  {
    route: { page: "learn", topic: "public", dataset: null },
    name: "Public data",
    about: "The same tools as for your data, on a public dataset.",
  },
];

/** Examples to learn from, and the published benchmarks: nothing here is the user's own data. */
export function Learn({
  route,
  datasets,
  config,
  jobs,
}: {
  route: LearnRoute;
  /** The public datasets on this computer. */
  datasets: readonly StoredDataset[];
  config: ConfigResponse;
  jobs: Jobs;
}) {
  if (route.topic === "benchmarks") {
    return (
      <div className="sheet">
        <header className="page-head">
          <h1>Benchmarks</h1>
          <p className="note">Measured recall, speed, build time and size of each index.</p>
        </header>
        <Dashboard />
      </div>
    );
  }
  const dataset = datasetOf(route, datasets);
  return (
    <>
      <div className="subbar">
        <nav className="segmented" aria-label="Topics">
          {TOPICS.map((topic) => (
            <a
              key={topic.name}
              href={hashOf(topic.route)}
              aria-current={topic.route.topic === route.topic ? "page" : undefined}
            >
              {topic.name}
            </a>
          ))}
        </nav>
        <span className="note">{TOPICS.find((topic) => topic.route.topic === route.topic)?.about}</span>
      </div>
      {route.topic === "points" && <Points config={config} />}
      {route.topic === "public" &&
        (dataset ? (
          <Workspace
            key={dataset.name}
            dataset={dataset}
            config={config}
            jobs={jobs}
            taken={datasets.map((d) => d.name)}
          />
        ) : (
          <div className="sheet">
            <section className="empty">
              <h2>No public dataset on this computer yet</h2>
              <p className="note">Download one, then reload this page (485 MB, 1.2 million word vectors):</p>
              <p>
                <code>uv run vecbench data import ann-benchmarks --dataset glove-100-angular</code>
              </p>
            </section>
          </div>
        ))}
    </>
  );
}
