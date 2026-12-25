import { useState } from "react";
import type { ConfigResponse, StoredDataset } from "../api";
import { DimensionChoice, IndexChoice, SeedInput, Slider, ivfHint } from "../playground/Controls";
import { type Params, consistent, searchedVectors } from "../playground/params";
import { Waiting } from "../waiting";

interface SettingsProps {
  dataset: StoredDataset;
  params: Params;
  config: ConfigResponse;
  onChange: (params: Params) => void;
}

/**
 * The fast index over a stored dataset and its search. efSearch and nprobe work at once. A new
 * index over the whole dataset can take minutes, so its build settings wait for a button.
 */
export function SearchSettings({
  dataset,
  params,
  config,
  searching,
  onChange,
}: SettingsProps & {
  /** A search with these settings runs; a new index over many vectors can take minutes. */
  searching: boolean;
}) {
  const ivf = params.approx === "ivf";
  const searched = dataset.n_searched;
  const minPointsPerCell = config.min_points_per_cell;
  const shared = { params, limits: config.stored_limits, minPointsPerCell, searched, onChange };

  // A draft holds only for the index it was made on: it ends when the index changes elsewhere.
  const base = JSON.stringify([params.approx, params.m, params.ef_construction, params.nlist]);
  const [draft, setDraft] = useState<{ base: string; params: Params } | null>(null);
  const edited =
    draft?.base === base
      ? { ...params, m: draft.params.m, ef_construction: draft.params.ef_construction, nlist: draft.params.nlist }
      : params;
  const build = { ...shared, params: edited, onChange: (next: Params) => setDraft({ base, params: next }) };
  const changed =
    edited.m !== params.m || edited.ef_construction !== params.ef_construction || edited.nlist !== params.nlist;
  return (
    <section className="settings" aria-label="Search settings">
      <h3>Settings</h3>
      <Slider name="k" label="Results (top-K)" max={searched} {...shared} />
      {ivf ? (
        <Slider name="nprobe" label="nprobe (cells scanned)" max={params.nlist} {...shared} />
      ) : (
        <Slider name="ef_search" label="efSearch" min={params.k} {...shared} />
      )}
      <details>
        <summary>
          More settings
          <span className="note">
            {ivf ? `IVF · nlist ${params.nlist}` : `HNSW · M ${params.m} · efConstruction ${params.ef_construction}`}
          </span>
        </summary>
        <div className="side-fold">
          <IndexChoice params={params} tooFewForCells={searched < minPointsPerCell} onChange={onChange} />
          {ivf ? (
            <Slider name="nlist" label="nlist (cells)" max={Math.floor(searched / minPointsPerCell)} {...build} />
          ) : (
            <>
              <Slider name="m" label="M (links per node)" {...build} />
              <Slider name="ef_construction" label="efConstruction" {...build} />
            </>
          )}
          <button
            type="button"
            className="button"
            disabled={!changed}
            onClick={() => onChange(consistent(edited, minPointsPerCell, searched))}
          >
            Rebuild the index
          </button>
          {searching && (
            <span className="note">
              <Waiting late>Searching with these settings…</Waiting>
            </span>
          )}
          <p className="note">
            The search reads {searchedVectors(dataset)} of {dataset.name}, in all {dataset.dim.toLocaleString("en-US")} dimensions, with
            cosine similarity.{" "}
            {ivf
              ? ivfHint(minPointsPerCell, "vectors")
              : "HNSW misses when the graph is weak or the search keeps too few candidates: raise M, efConstruction or efSearch."}
          </p>
        </div>
      </details>
    </section>
  );
}

/** What the map draws. It never changes the search. */
export function MapSettings({ dataset, params, config, onChange }: SettingsProps) {
  const searched = dataset.n_searched;
  const limits = config.stored_limits;
  return (
    <div className="map-settings">
      <DimensionChoice dimensions={config.dimensions} params={params} onChange={onChange} />
      {searched > limits.n_points.min && (
        <>
          <Slider
            name="n_points"
            label="Dots on the map"
            step={100}
            max={searched}
            params={params}
            limits={limits}
            minPointsPerCell={config.min_points_per_cell}
            searched={searched}
            onChange={onChange}
          />
          <SeedInput label="Sample seed" params={params} onChange={onChange} />
        </>
      )}
    </div>
  );
}
