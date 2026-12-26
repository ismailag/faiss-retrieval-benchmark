import { type ReactNode, useState } from "react";
import { type Advice, type AdviceSetting, type ConfigResponse, type StoredDataset, api } from "../api";
import { useRequest } from "../useRequest";
import { Skeleton } from "../waiting";
import { type Jobs, StartJob } from "../workspace/jobs";
import { type Params, consistent } from "./params";

/** The recall a fast index must reach: loose, usual and strict. */
const TARGETS = [0.9, 0.95, 0.99] as const;

/**
 * The search settings with an advised setting and the k it was measured for, or null when the page
 * cannot search with exactly that setting.
 */
export function settingsFrom(
  fast: AdviceSetting,
  k: number,
  params: Params,
  limits: ConfigResponse["limits"],
  minPointsPerCell: number,
  searched: number,
): Params | null {
  const changes: Partial<Params> = fast.hnsw
    ? { approx: "hnsw", ...fast.hnsw, ef_search: fast.ef_search ?? 0 }
    : { approx: "ivf", nlist: fast.ivf?.nlist ?? 0, nprobe: fast.nprobe ?? 0 };
  const names = fast.hnsw ? (["m", "ef_construction", "ef_search"] as const) : (["nlist", "nprobe"] as const);
  const next = consistent({ ...params, ...changes, k }, minPointsPerCell, searched);
  const exactly = names.every(
    (name) => next[name] === changes[name] && next[name] >= limits[name].min && next[name] <= limits[name].max,
  );
  return exactly ? next : null;
}

/** Both answers of the advisor. How they were measured is folded, with `children` after it. */
export function AdviceView({
  advice,
  settings,
  inUse,
  onUse,
  children,
}: {
  advice: Advice;
  /** The parameters the button sets; null when the page cannot use the advised index. */
  settings: Params | null;
  inUse: boolean;
  onUse: (params: Params) => void;
  children?: ReactNode;
}) {
  const { fast } = advice;
  return (
    <>
      <p className="note">Average over {advice.n_queries.toLocaleString("en-US")} queries, not this query.</p>
      <div className="advice-answers">
        <div>
          <h4>Best overall</h4>
          <p className="advice-name">{bestOverall(advice)}</p>
          <p className="note">{advice.best_reason}</p>
        </div>
        <div>
          <h4>Best fast index</h4>
          <p className="advice-name">{fast ? fast.label : "None"}</p>
          {!fast && <p className="note">{advice.fast_reason}</p>}
          {fast && (
            <button type="button" className="button" disabled={inUse || settings === null} onClick={() => settings && onUse(settings)}>
              {inUse ? "In use" : "Use these settings"}
            </button>
          )}
          {fast && settings === null && (
            <span className="note"> This setting is outside the limits of the search settings above.</span>
          )}
        </div>
      </div>
      <details>
        <summary>How this was measured</summary>
        <div className="more-body">
          {fast && <p className="note">{advice.fast_reason}</p>}
          <p className="note">
            Measured on this computer over all {advice.n_base.toLocaleString("en-US")} vectors with the dataset's own{" "}
            {advice.n_queries.toLocaleString("en-US")} queries, one thread per query. The recall is an average: one
            question can lose more texts, most of all when no text is close to it. Only exact search never loses one.
          </p>
          {children}
        </div>
      </details>
    </>
  );
}

/** The name of the best index overall, which can be exact search. */
const bestOverall = ({ best, fast }: Advice): string => (best === "fast" && fast ? fast.label : "Exact search");

/**
 * The answer of the advisor in one line, for the title of its closed part. `advice` is undefined
 * while it loads, and null when the dataset was not measured yet.
 */
export function adviceLine(advice: Advice | null | undefined): string {
  if (advice === undefined) return "Loading…";
  return advice === null ? "Not measured yet" : bestOverall(advice);
}

/** The best settings for the recall the user needs, once they were measured on this dataset. */
export function AdviceCard({
  dataset,
  params,
  config,
  jobs,
  onUse,
}: {
  dataset: StoredDataset;
  params: Params;
  config: ConfigResponse;
  jobs: Jobs;
  onUse: (params: Params) => void;
}) {
  const { stored_limits: limits, min_points_per_cell } = config;
  const [target, setTarget] = useState<number>(0.95);
  const advice = useRequest(
    `${dataset.name}|${target}|${jobs.ended}`,
    (signal) => api.storedAdvice(dataset.name, target, signal),
    0,
  );
  const measure = (label: string) => (
    <StartJob jobs={jobs} body={() => ({ kind: "advise", dataset: dataset.name })}>
      {label}
    </StartJob>
  );
  const fast = advice.data?.fast;
  const settings =
    advice.data && fast ? settingsFrom(fast, advice.data.k, params, limits, min_points_per_cell, dataset.n_searched) : null;
  const inUse = settings !== null && JSON.stringify(settings) === JSON.stringify(params);
  return (
    <details className="more advice">
      <summary>
        Recommended settings
        <span className="note">{advice.error ? "Not available" : adviceLine(advice.data)}</span>
      </summary>
      <div className="more-body">
        {advice.error && (
          <>
            <p className="note">{advice.error}</p>
            {measure("Measure again")}
          </>
        )}
        {!advice.error && advice.data === undefined && <Skeleton rows={3} message="Loading the advice…" />}
        {!advice.error && advice.data === null && (
          <>
            <p className="note">
              Not measured yet. This takes about a minute for a few thousand vectors, and hours for a million. You can
              stop it at any time.
            </p>
            {measure("Find the best settings")}
          </>
        )}
        {!advice.error && advice.data && (
          <AdviceView advice={advice.data} settings={settings} inUse={inUse} onUse={onUse}>
            <div className="advice-target">
              <span className="note">Average recall that a fast index must reach</span>
              <div className="segmented" role="group" aria-label="average recall a fast index must reach">
                {TARGETS.map((t) => (
                  <button key={t} type="button" aria-pressed={t === target} onClick={() => setTarget(t)}>
                    ≥ {t.toFixed(2)}
                  </button>
                ))}
              </div>
            </div>
            {measure("Measure again")}
          </AdviceView>
        )}
      </div>
    </details>
  );
}
