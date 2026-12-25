import { useState } from "react";
import { api } from "./api";
import { Connect } from "./workspace/Connect";
import { DataList } from "./workspace/DataList";
import { JobBar } from "./workspace/JobBar";
import { Workspace } from "./workspace/Workspace";
import { useJobs } from "./workspace/jobs";
import { Learn } from "./learn/Learn";
import { type Route, hashOf, useRoute } from "./route";
import { useRequest } from "./useRequest";
import { Skeleton } from "./waiting";

const HOME: Route = { page: "data", dataset: null };

export function App() {
  const route = useRoute();
  const health = useRequest("health", () => api.health(), 0);
  const config = useRequest("config", () => api.config(), 0);
  const jobs = useJobs();
  // The list changes when a job ends (new data, a question model) and when a dataset is removed.
  const [removed, setRemoved] = useState(0);
  const datasets = useRequest(`datasets:${jobs.ended}:${removed}`, () => api.datasets(), 0);

  const opening = (
    <section className="card">
      <Skeleton rows={6} message="Opening the page…" />
    </section>
  );
  const page = () => {
    // The banner above says what went wrong.
    if (!config.data || !datasets.data) return config.error || datasets.error ? null : opening;
    const taken = datasets.data.map((d) => d.name);
    if (route.page === "learn") {
      return <Learn route={route} datasets={datasets.data.filter((d) => d.public)} config={config.data} jobs={jobs} />;
    }
    if (route.page === "connect") return <Connect jobs={jobs} taken={taken} />;
    if (route.dataset === null) {
      return (
        <DataList datasets={datasets.data.filter((d) => !d.public)} onRemoved={() => setRemoved((n) => n + 1)} />
      );
    }
    const dataset = datasets.data.find((d) => d.name === route.dataset);
    if (dataset) {
      return <Workspace key={dataset.name} dataset={dataset} config={config.data} jobs={jobs} taken={taken} />;
    }
    if (datasets.loading) return opening;
    return (
      <p>
        There is no dataset {route.dataset} on this computer. <a href={hashOf(HOME)}>Show your data</a>
      </p>
    );
  };

  return (
    <>
      <header className="topbar">
        <div className="brand">
          vecbench<small>test vector search on your own data</small>
        </div>
        <nav className="tabs" aria-label="Pages">
          <a className="tab" href={hashOf(HOME)} aria-current={route.page === "learn" ? undefined : "page"}>
            Your data
          </a>
          <a
            className="tab"
            href={hashOf({ page: "learn", topic: "points" })}
            aria-current={route.page === "learn" ? "page" : undefined}
          >
            Learn
          </a>
        </nav>
        {(route.page === "learn" || !health.data) && (
          <span className="status-pill">
            {health.data
              ? `FAISS ${health.data.faiss_version} · ${health.data.omp_threads} thread per request`
              : "API: connecting…"}
          </span>
        )}
      </header>
      {health.error && (
        <div className="banner">
          The API is not reachable ({health.error}). Start it with <code>uv run vecbench serve</code>{" "}
          and reload this page.
        </div>
      )}
      {datasets.error && !health.error && (
        <div className="banner">Your data could not be listed: {datasets.error}</div>
      )}
      <JobBar jobs={jobs} shown={"dataset" in route ? route.dataset : null} />
      <main className="page">{page()}</main>
    </>
  );
}
