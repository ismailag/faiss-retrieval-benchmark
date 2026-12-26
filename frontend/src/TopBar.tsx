import type { StoredDataset } from "./api";
import { DatabaseIcon, Logo } from "./icons";
import { type Route, datasetOf, hashOf } from "./route";

const LIST: Route = { page: "data", dataset: null };

/** The pages, and which of them an address belongs to. */
const PAGES: { name: string; route: Route; holds: (route: Route) => boolean }[] = [
  { name: "Explore", route: LIST, holds: (route) => route.page !== "learn" },
  {
    name: "Benchmark",
    route: { page: "learn", topic: "benchmarks" },
    holds: (route) => route.page === "learn" && route.topic === "benchmarks",
  },
  {
    name: "Learn",
    route: { page: "learn", topic: "points" },
    holds: (route) => route.page === "learn" && route.topic !== "benchmarks",
  },
];

/** The dataset on screen, and the way to the others: each choice is the address of a page. */
function DatasetPick({ dataset, datasets, route }: { dataset: StoredDataset; datasets: readonly StoredDataset[]; route: Route }) {
  const own = route.page === "data";
  return (
    <div className="dataset-pick">
      <DatabaseIcon />
      <select
        aria-label="Dataset"
        value={dataset.name}
        onChange={(event) => {
          window.location.hash = event.target.value;
        }}
      >
        {datasets.map((d) => (
          <option
            key={d.name}
            value={d === dataset ? d.name : hashOf(own ? { page: "data", dataset: d.name } : { page: "learn", topic: "public", dataset: d.name })}
          >
            {d.name}
          </option>
        ))}
        {own && <hr />}
        {own && <option value={hashOf(LIST)}>All your data</option>}
        {own && <option value={hashOf({ page: "connect" })}>Connect data…</option>}
      </select>
      <span className="dataset-size">
        {dataset.n_vectors.toLocaleString("en-US")} vectors · {dataset.dim.toLocaleString("en-US")} dimensions
      </span>
    </div>
  );
}

/** On every page: the name of the tool, the data on screen and the pages. */
export function TopBar({
  route,
  datasets,
  status,
}: {
  route: Route;
  datasets: readonly StoredDataset[];
  /** The state of the server, while it is not simply running. */
  status?: string;
}) {
  const dataset = datasetOf(route, datasets);
  return (
    <header className="topbar">
      <a className="brand" href={hashOf(LIST)}>
        <Logo />
        vecbench
      </a>
      {dataset && (
        <DatasetPick dataset={dataset} datasets={datasets.filter((d) => d.public === dataset.public)} route={route} />
      )}
      {status && <span className="topbar-status">{status}</span>}
      <nav className="tabs" aria-label="Pages">
        {PAGES.map(({ name, route: to, holds }) => (
          <a key={name} className="tab" href={hashOf(to)} aria-current={holds(route) ? "page" : undefined}>
            {name}
          </a>
        ))}
      </nav>
    </header>
  );
}
