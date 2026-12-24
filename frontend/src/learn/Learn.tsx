import type { ConfigResponse, StoredDataset } from "../api";
import { Dashboard } from "../dashboard/Dashboard";
import { Workspace } from "../workspace/Workspace";
import { type Route, hashOf } from "../route";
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
  {
    route: { page: "learn", topic: "benchmarks" },
    name: "Benchmarks",
    about: "Measured recall, speed, build time and size of each index.",
  },
];

/** The chosen public dataset, else the first one. */
function PublicData({
  datasets,
  chosen,
  config,
  jobs,
}: {
  datasets: readonly StoredDataset[];
  chosen: string | null;
  config: ConfigResponse;
  jobs: Jobs;
}) {
  const dataset = datasets.find((d) => d.name === chosen) ?? datasets[0];
  if (!dataset) {
    return (
      <section className="card empty">
        <h2>No public dataset on this computer yet</h2>
        <p className="note">Download one, then reload this page (485 MB, 1.2 million word vectors):</p>
        <p>
          <code>uv run vecbench data import ann-benchmarks --dataset glove-100-angular</code>
        </p>
      </section>
    );
  }
  return (
    <>
      {datasets.length > 1 && (
        <nav className="toolbar" aria-label="Public datasets">
          {datasets.map((d) => (
            <a
              key={d.name}
              href={hashOf({ page: "learn", topic: "public", dataset: d.name })}
              aria-current={d === dataset ? "page" : undefined}
            >
              {d.name}
            </a>
          ))}
        </nav>
      )}
      <Workspace
        key={dataset.name}
        dataset={dataset}
        config={config}
        jobs={jobs}
        taken={datasets.map((d) => d.name)}
      />
    </>
  );
}

/** Examples to learn from: nothing here is the user's own data. */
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
  return (
    <div className="stack">
      <div className="mode-switch">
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
      {route.topic === "public" && <PublicData datasets={datasets} chosen={route.dataset} config={config} jobs={jobs} />}
      {route.topic === "benchmarks" && <Dashboard />}
    </div>
  );
}
