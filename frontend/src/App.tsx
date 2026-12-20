import { useState } from "react";
import { api } from "./api";
import { Dashboard } from "./dashboard/Dashboard";
import { Playground } from "./playground/Playground";
import { useRequest } from "./useRequest";

type Tab = "playground" | "benchmarks";

export function App() {
  const [tab, setTab] = useState<Tab>("playground");
  const health = useRequest("health", () => api.health(), 0);
  const config = useRequest("config", () => api.config(), 0);

  return (
    <>
      <header className="topbar">
        <div className="brand">
          vecbench<small>exact vs HNSW vs IVF vector search</small>
        </div>
        <nav className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className="tab"
            aria-selected={tab === "playground"}
            onClick={() => setTab("playground")}
          >
            Playground<span className="tag">2-D / 3-D · synthetic or your data · educational</span>
          </button>
          <button
            type="button"
            role="tab"
            className="tab"
            aria-selected={tab === "benchmarks"}
            onClick={() => setTab("benchmarks")}
          >
            Benchmarks<span className="tag">100-d and 128-d · cosine · measured</span>
          </button>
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
      <main className="page">
        {tab === "playground" ? (
          config.data ? (
            <Playground config={config.data} />
          ) : (
            <p className="note">{config.error ? "" : "Loading the playground…"}</p>
          )
        ) : (
          <Dashboard />
        )}
      </main>
    </>
  );
}
