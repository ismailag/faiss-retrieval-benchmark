import { api } from "./api";
import { DataList } from "./workspace/DataList";
import { Workspace } from "./workspace/Workspace";
import { Learn } from "./learn/Learn";
import { type Route, hashOf, useRoute } from "./route";
import { useRequest } from "./useRequest";

const HOME: Route = { page: "data", dataset: null };

export function App() {
  const route = useRoute();
  const health = useRequest("health", () => api.health(), 0);
  const config = useRequest("config", () => api.config(), 0);
  const datasets = useRequest("datasets", () => api.datasets(), 0);

  const page = () => {
    if (!config.data || !datasets.data) return <p className="note">{config.error ? "" : "Loading…"}</p>;
    if (route.page === "learn") {
      return <Learn route={route} datasets={datasets.data.filter((d) => d.public)} config={config.data} />;
    }
    if (route.dataset === null) return <DataList datasets={datasets.data.filter((d) => !d.public)} />;
    const dataset = datasets.data.find((d) => d.name === route.dataset);
    if (dataset) return <Workspace key={dataset.name} dataset={dataset} config={config.data} />;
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
        <span className="status-pill">
          {health.data
            ? `FAISS ${health.data.faiss_version} · ${health.data.omp_threads} thread per request`
            : "API: connecting…"}
        </span>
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
      <main className="page">{page()}</main>
    </>
  );
}
