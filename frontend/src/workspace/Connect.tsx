import { type ReactNode, useEffect, useState } from "react";
import { type NewJob, type QdrantCollection, type QdrantSource, type S3VectorsIndex, type S3VectorsSource, api } from "../api";
import { hashOf } from "../route";
import { type RequestState, useRequest } from "../useRequest";
import { Skeleton } from "../waiting";
import {
  diskSize,
  distanceNote,
  given,
  nameProblem,
  qdrantImport,
  s3VectorsImport,
  suggestName,
} from "./connecting";
import { OPEN_KEY, PickField, TextField, sendsKeyInTheOpen } from "./fields";
import { type Jobs, StartJob } from "./jobs";

interface CopyProps {
  jobs: Jobs;
  /** The names of the datasets that are here already. */
  taken: readonly string[];
  onCopy: (dataset: string) => void;
}

function Step({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return (
    <li className="card step">
      <h2>
        <span className="step-number">{number}</span>
        {title}
      </h2>
      {children}
    </li>
  );
}

/** The answer to the question `key`, or that it is on its way, or why it did not come. */
function answered<T>(state: RequestState<T>, key: string | null): { data?: T; note?: ReactNode } {
  if (key === null) return {};
  if (state.loading) return { note: <Skeleton rows={3} message="Asking the database what it holds…" /> };
  if (state.error) {
    return {
      note: (
        <p className="problem" role="alert">
          {state.error}
        </p>
      ),
    };
  }
  return state.dataKey === key ? { data: state.data } : {};
}

const options = (names: readonly string[]) => names.map((name) => ({ value: name, name }));

/** The text field to keep: the one with the longest texts first, and "none" last. */
function TextChoice({
  label,
  fields,
  value,
  onChange,
}: {
  label: string;
  fields: readonly string[];
  value: string;
  onChange: (value: string) => void;
}) {
  const hint =
    fields.length === 0
      ? "No field with text was found in the first entries. Without text you get the map and the search settings, but no questions."
      : value === ""
        ? "Without text you get the map and the search settings, but no questions."
        : "Only this field is copied. No other field is.";
  return (
    <PickField
      label={label}
      value={value}
      options={[...options(fields), { value: "", name: "No text" }]}
      onChange={onChange}
      hint={hint}
    />
  );
}

/** The name of the copy, what the copy does, and the button that starts it. */
function CopyStep({
  source,
  about,
  distance,
  body,
  jobs,
  taken,
  onCopy,
}: CopyProps & {
  /** The name of the collection or index. */
  source: string;
  about: string;
  distance: string;
  body: (name: string) => NewJob;
}) {
  const [name, setName] = useState(() => suggestName(source, taken));
  const problem = nameProblem(name, taken);
  const note = distanceNote(distance);
  return (
    <>
      <TextField
        label="Name of the copy"
        value={name}
        onChange={setName}
        hint={problem && <span className="problem">{problem}</span>}
      />
      <p className="note">{about} Your database is only read. It does not change.</p>
      {note && <p className="note">{note}</p>}
      <StartJob jobs={jobs} body={() => body(name)} disabled={problem !== undefined} onStart={() => onCopy(name)}>
        Copy to this computer
      </StartJob>
    </>
  );
}

export function QdrantCopy({
  server,
  collection,
  ...copy
}: CopyProps & { server: QdrantSource; collection: QdrantCollection }) {
  const [vector, setVector] = useState(collection.vectors[0]?.name ?? "");
  const [textField, setTextField] = useState(collection.text_fields[0] ?? "");
  const chosen = collection.vectors.find((v) => (v.name ?? "") === vector);
  if (!chosen) return <p className="problem">This collection has no vectors that this tool can copy.</p>;
  const points = collection.n_points;
  const about =
    points === null
      ? `Each vector has ${chosen.dim.toLocaleString("en-US")} numbers.`
      : `About ${points.toLocaleString("en-US")} vectors, ${diskSize(points, chosen.dim)} on this computer.`;
  return (
    <>
      {collection.vectors.length > 1 && (
        <PickField
          label="Vector"
          value={vector}
          options={collection.vectors.map((v) => ({
            value: v.name ?? "",
            name: `${v.name ?? "(no name)"} · ${v.dim.toLocaleString("en-US")} dimensions`,
          }))}
          onChange={setVector}
        />
      )}
      <TextChoice label="Field with the text" fields={collection.text_fields} value={textField} onChange={setTextField} />
      <CopyStep
        source={collection.name}
        about={about}
        distance={chosen.distance}
        body={(name) => qdrantImport(server, collection, { vector, textField, name })}
        {...copy}
      />
    </>
  );
}

export function S3VectorsCopy({
  source,
  index,
  ...copy
}: CopyProps & { source: S3VectorsSource & { bucket: string }; index: S3VectorsIndex }) {
  const [textKey, setTextKey] = useState(index.text_keys[0] ?? "");
  return (
    <>
      <TextChoice label="Metadata key with the text" fields={index.text_keys} value={textKey} onChange={setTextKey} />
      <CopyStep
        source={index.name}
        about={`Each vector has ${index.dim.toLocaleString("en-US")} numbers. S3 Vectors does not say how many vectors there are.`}
        distance={index.distance}
        body={(name) => s3VectorsImport(source, index, { textKey, name })}
        {...copy}
      />
    </>
  );
}

/** The fields of step 1. "Look" sends them; asking again with the same ones looks again. */
function Where({
  children,
  ready,
  onLook,
}: {
  children: ReactNode;
  ready: boolean;
  onLook: () => void;
}) {
  return (
    <form
      className="fields"
      onSubmit={(event) => {
        event.preventDefault();
        if (ready) onLook();
      }}
    >
      {children}
      <button type="submit" className="button primary" disabled={!ready}>
        Connect
      </button>
    </form>
  );
}

/** One look at a source; `turn` makes a second look with the same fields a new request. */
interface Look<T> {
  source: T;
  turn: number;
}

const keyOf = (...parts: unknown[]) => JSON.stringify(parts);

function Qdrant({ where, ...copy }: CopyProps & { where: ReactNode }) {
  const [url, setUrl] = useState("http://localhost:6333");
  const [key, setKey] = useState("");
  const [look, setLook] = useState<Look<QdrantSource> | null>(null);
  const [picked, setPicked] = useState("");

  const serverKey = look && keyOf(look);
  const server = answered(
    useRequest(serverKey, (signal) => api.inspectQdrant(look?.source ?? { url }, signal), 0),
    serverKey,
  );
  const collections = server.data?.collections;
  const name = picked || (collections?.length === 1 ? (collections[0] ?? "") : "");
  const collectionKey = look && collections && name ? keyOf(look, name) : null;
  const found = answered(
    useRequest(
      collectionKey,
      (signal) => api.inspectQdrant({ ...(look?.source ?? { url }), collection: name }, signal),
      0,
    ),
    collectionKey,
  );
  const collection = found.data?.collection;
  return (
    <>
      <Step number={1} title="Where is your data?">
        {where}
        <Where
          ready={url.trim() !== ""}
          onLook={() => {
            setPicked("");
            setLook({ source: { url: url.trim(), api_key: given(key) }, turn: (look?.turn ?? 0) + 1 });
          }}
        >
          <TextField label="Address of Qdrant" value={url} onChange={setUrl} placeholder="https://…:6333" />
          <TextField
            label="API key, if your Qdrant needs one"
            value={key}
            onChange={setKey}
            secret
            hint={key && sendsKeyInTheOpen(url) ? OPEN_KEY : "The key is not saved."}
          />
        </Where>
        {server.note}
      </Step>
      {look && collections && (
        <Step number={2} title="What do you want to copy?">
          {collections.length === 0 ? (
            <p className="note">This Qdrant has no collections.</p>
          ) : (
            <PickField
              label="Collection"
              value={name}
              options={options(collections)}
              onChange={setPicked}
              empty={collections.length > 1 ? "Choose a collection" : undefined}
            />
          )}
          {found.note}
          {collection && <QdrantCopy key={`${look.turn}:${name}`} server={look.source} collection={collection} {...copy} />}
        </Step>
      )}
    </>
  );
}

function S3Vectors({ where, ...copy }: CopyProps & { where: ReactNode }) {
  const [region, setRegion] = useState("");
  const [profile, setProfile] = useState("");
  const [look, setLook] = useState<Look<S3VectorsSource> | null>(null);
  const [pickedBucket, setBucket] = useState("");
  const [pickedIndex, setIndex] = useState("");

  const accountKey = look && keyOf(look);
  const account = answered(
    useRequest(accountKey, (signal) => api.inspectS3Vectors(look?.source ?? {}, signal), 0),
    accountKey,
  );
  const buckets = account.data?.buckets;
  const bucket = pickedBucket || (buckets?.length === 1 ? (buckets[0] ?? "") : "");
  const bucketKey = look && buckets && bucket ? keyOf(look, bucket) : null;
  const inBucket = answered(
    useRequest(bucketKey, (signal) => api.inspectS3Vectors({ ...look?.source, bucket }, signal), 0),
    bucketKey,
  );
  const indexes = inBucket.data?.indexes;
  const index = pickedIndex || (indexes?.length === 1 ? (indexes[0] ?? "") : "");
  const indexKey = look && indexes && index ? keyOf(look, bucket, index) : null;
  const found = answered(
    useRequest(indexKey, (signal) => api.inspectS3Vectors({ ...look?.source, bucket, index }, signal), 0),
    indexKey,
  );
  return (
    <>
      <Step number={1} title="Where is your data?">
        {where}
        <Where
          ready
          onLook={() => {
            setBucket("");
            setIndex("");
            setLook({ source: { region: given(region), profile: given(profile) }, turn: (look?.turn ?? 0) + 1 });
          }}
        >
          <TextField label="AWS region" value={region} onChange={setRegion} placeholder="From your AWS settings" />
          <TextField
            label="AWS profile"
            value={profile}
            onChange={setProfile}
            placeholder="From your AWS settings"
            hint="This uses the AWS login of this computer. The page asks for no AWS key."
          />
        </Where>
        {account.note}
      </Step>
      {look && buckets && (
        <Step number={2} title="What do you want to copy?">
          {buckets.length === 0 ? (
            <p className="note">There are no vector buckets in this region.</p>
          ) : (
            <PickField
              label="Vector bucket"
              value={bucket}
              options={options(buckets)}
              onChange={(chosen) => {
                setBucket(chosen);
                setIndex("");
              }}
              empty={buckets.length > 1 ? "Choose a bucket" : undefined}
            />
          )}
          {inBucket.note}
          {indexes?.length === 0 && <p className="note">This bucket has no indexes.</p>}
          {indexes && indexes.length > 0 && (
            <PickField
              label="Index"
              value={index}
              options={options(indexes)}
              onChange={setIndex}
              empty={indexes.length > 1 ? "Choose an index" : undefined}
            />
          )}
          {found.note}
          {found.data?.index && (
            <S3VectorsCopy
              key={`${look.turn}:${bucket}:${index}`}
              source={{ ...look.source, bucket }}
              index={found.data.index}
              {...copy}
            />
          )}
        </Step>
      )}
    </>
  );
}

const KINDS = [
  { kind: "qdrant", name: "Qdrant" },
  { kind: "s3vectors", name: "Amazon S3 Vectors" },
] as const;
type Kind = (typeof KINDS)[number]["kind"];

/** Copy a collection or an index to this computer: where it is, what to copy, then its model. */
export function Connect({ jobs, taken }: { jobs: Jobs; taken: readonly string[] }) {
  const [kind, setKind] = useState<Kind>("qdrant");
  const [copying, setCopying] = useState<string | null>(null);

  // The user waited here for the copy, so show it.
  const { job } = jobs;
  const ready = job?.kind === "import" && job.status === "succeeded" && job.dataset === copying;
  useEffect(() => {
    if (ready && copying) window.location.hash = hashOf({ page: "data", dataset: copying });
  }, [ready, copying]);

  const Source = kind === "qdrant" ? Qdrant : S3Vectors;
  const where = (
    <div className="segmented" role="group" aria-label="database">
      {KINDS.map((k) => (
        <button key={k.kind} type="button" aria-pressed={k.kind === kind} onClick={() => setKind(k.kind)}>
          {k.name}
        </button>
      ))}
    </div>
  );
  return (
    <div className="sheet">
      <header className="page-head">
        <h1>Connect data</h1>
      </header>
      <ol className="steps">
        <Source where={where} jobs={jobs} taken={taken} onCopy={setCopying} />
        <Step number={3} title="Which model made the vectors?">
          <p className="note">
            You choose the question model after the copy, on the page of your data. The page opens when the copy is
            ready.
          </p>
        </Step>
      </ol>
    </div>
  );
}
