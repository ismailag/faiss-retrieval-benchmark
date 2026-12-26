import { useState } from "react";
import type { ConfigResponse, StoredDataset } from "../api";
import { HINTS, IndexChoice, SeedInput, Slider, ivfHint } from "../playground/Controls";
import { type Params, consistent, searchedVectors } from "../playground/params";
import { Waiting } from "../waiting";

/**
 * The fast index over a stored dataset and its search. efSearch and nprobe work at once. A new
 * index over the whole dataset can take minutes, so its build settings wait for a button. The
 * sample that the map draws is here too; it never changes the search.
 */
export function SearchSettings({
  dataset,
  params,
  config,
  searching,
  onChange,
}: {
  dataset: StoredDataset;
  params: Params;
  config: ConfigResponse;
  onChange: (params: Params) => void;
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
    <section className="settings" aria-label="Retrieval">
      <header className="side-head">
        <h2>Retrieval</h2>
        <IndexChoice params={params} tooFewForCells={searched < minPointsPerCell} onChange={onChange} />
      </header>
      <Slider name="k" label="Top K" hint={HINTS.k} max={searched} {...shared} />
      {ivf ? (
        <Slider name="nprobe" label="nprobe" hint={HINTS.nprobe} max={params.nlist} {...shared} />
      ) : (
        <Slider name="ef_search" label="efSearch" hint={HINTS.ef_search} min={params.k} {...shared} />
      )}
      <details className="more">
        <summary>
          Advanced settings
          <span className="note">
            {ivf ? `nlist ${params.nlist}` : `M ${params.m} · efConstruction ${params.ef_construction}`}
          </span>
        </summary>
        <div className="more-body">
          {ivf ? (
            <Slider
              name="nlist"
              label="nlist"
              hint={HINTS.nlist}
              max={Math.floor(searched / minPointsPerCell)}
              {...build}
            />
          ) : (
            <>
              <Slider name="m" label="M" hint={HINTS.m} {...build} />
              <Slider name="ef_construction" label="efConstruction" hint={HINTS.ef_construction} {...build} />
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
          {searched > config.stored_limits.n_points.min && (
            <div className="more-group" role="group" aria-label="Map sample">
              <h3>Map sample</h3>
              <Slider name="n_points" label="Dots" step={100} max={searched} {...shared} />
              <SeedInput label="Sample seed" params={params} onChange={onChange} />
              <p className="note">A change draws a new map. It does not change the search.</p>
            </div>
          )}
        </div>
      </details>
    </section>
  );
}
