import { useMemo, useSyncExternalStore } from "react";
import type { StoredDataset } from "./api";

/** The page on screen. It lives in the address, so a reload and the Back button keep it. */
export type Route =
  | { page: "data"; dataset: string | null }
  | { page: "connect" }
  | { page: "learn"; topic: "points" | "benchmarks" }
  | { page: "learn"; topic: "public"; dataset: string | null };

/** The page an address names; the list of the user's data for an address that names none. */
export function routeOf(hash: string): Route {
  const [page, second, third, ...rest] = hash.replace(/^#\/?/, "").split("/");
  const home: Route = { page: "data", dataset: null };
  if (rest.length > 0) return home;
  if (page === "connect" && second === undefined) return { page };
  if (page === "data" && second && third === undefined) return { page: "data", dataset: second };
  if (page !== "learn") return home;
  if (second === "public") return { page: "learn", topic: "public", dataset: third || null };
  return { page: "learn", topic: second === "benchmarks" ? "benchmarks" : "points" };
}

/** The address of a page, for a link. */
export function hashOf(route: Route): string {
  if (route.page === "connect") return "#/connect";
  if (route.page === "data") return route.dataset === null ? "#/" : `#/data/${route.dataset}`;
  const topic = `#/learn/${route.topic}`;
  return route.topic === "public" && route.dataset !== null ? `${topic}/${route.dataset}` : topic;
}

/** The dataset that a page shows: the one in its address; for public data, else the first one. */
export function datasetOf(route: Route, datasets: readonly StoredDataset[]): StoredDataset | undefined {
  if (route.page === "data") return datasets.find((d) => d.name === route.dataset);
  if (route.page !== "learn" || route.topic !== "public") return undefined;
  const all = datasets.filter((d) => d.public);
  return all.find((d) => d.name === route.dataset) ?? all[0];
}

function onHashChange(changed: () => void): () => void {
  window.addEventListener("hashchange", changed);
  return () => window.removeEventListener("hashchange", changed);
}

export function useRoute(): Route {
  const hash = useSyncExternalStore(onHashChange, () => window.location.hash);
  return useMemo(() => routeOf(hash), [hash]);
}
