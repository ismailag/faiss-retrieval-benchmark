import { useState } from "react";
import type { NewJob, StoredDataset } from "../api";
import { given, nameProblem, suggestName } from "./connecting";
import { OPEN_KEY, TextField, sendsKeyInTheOpen } from "./fields";
import { type Jobs, StartJob } from "./jobs";

/** BGE-M3 gives this many numbers per text, so it cannot have made vectors of another size. */
const BGE_M3_DIM = 1_024;

/** What the user knows about their own model. */
export interface OwnModel {
  url: string;
  model: string;
  key: string;
  textPrefix: string;
  questionPrefix: string;
}

/** The check of BGE-M3 on this computer, or of the user's own model. */
export function checkModel(dataset: string, own?: OwnModel): NewJob {
  if (!own) return { kind: "check_model", dataset };
  return {
    kind: "check_model",
    dataset,
    url: own.url.trim(),
    model: own.model.trim(),
    api_key: given(own.key),
    // Not trimmed: a prefix such as "query: " ends with a space.
    text_prefix: own.textPrefix || undefined,
    question_prefix: own.questionPrefix || undefined,
  };
}

/** Where the texts and the questions go, for a sentence. */
export const hostOf = (url: string): string =>
  (URL.canParse(url.trim()) && new URL(url.trim()).host) || "the address of your model";

type Way = "bge" | "own" | "new";

function Own({ dataset, jobs }: { dataset: StoredDataset; jobs: Jobs }) {
  const [own, setOwn] = useState<OwnModel>({ url: "", model: "", key: "", textPrefix: "", questionPrefix: "" });
  const set = (field: keyof OwnModel) => (value: string) => setOwn((all) => ({ ...all, [field]: value }));
  return (
    <div className="fields">
      <TextField
        label="Address of the model"
        value={own.url}
        onChange={set("url")}
        placeholder="https://…/v1"
        hint="An address in the style of OpenAI: the tool adds /embeddings to it."
      />
      <TextField label="Name of the model" value={own.model} onChange={set("model")} />
      <TextField
        label="API key, if the model needs one"
        value={own.key}
        onChange={set("key")}
        secret
        hint={
          own.key && sendsKeyInTheOpen(own.url)
            ? OPEN_KEY
            : "The key is not saved. After a restart of the server you give it again."
        }
      />
      <details>
        <summary className="note">Was something put in front of each text?</summary>
        <TextField
          label="In front of each text, when its vector was made"
          value={own.textPrefix}
          onChange={set("textPrefix")}
          placeholder="passage: "
        />
        <TextField
          label="In front of each question"
          value={own.questionPrefix}
          onChange={set("questionPrefix")}
          placeholder="query: "
          hint="The check cannot test this one."
        />
      </details>
      <p>
        <strong>Up to 20 of your texts now, and every question later, go to {hostOf(own.url)}.</strong>
      </p>
      <StartJob jobs={jobs} body={() => checkModel(dataset.name, own)} disabled={!own.url.trim() || !own.model.trim()}>
        Check this model
      </StartJob>
    </div>
  );
}

function NewVectors({ dataset, jobs, taken }: { dataset: StoredDataset; jobs: Jobs; taken: readonly string[] }) {
  const [name, setName] = useState(() => suggestName(`${dataset.name}-bge`, taken));
  const problem = nameProblem(name, taken);
  return (
    <div className="fields">
      <p className="note">
        This makes a second dataset: your texts with new vectors from BGE-M3. Then you test your texts with BGE-M3, not
        your own vectors. Your texts stay on this computer. Thousands of texts take many minutes. You see the progress,
        and you can stop it. The first use downloads the model once, 586 MB.
      </p>
      <TextField
        label="Name of the new dataset"
        value={name}
        onChange={setName}
        hint={problem && <span className="problem">{problem}</span>}
      />
      <StartJob
        jobs={jobs}
        body={() => ({ kind: "embed", source: dataset.name, name })}
        disabled={problem !== undefined}
      >
        Make new vectors
      </StartJob>
    </div>
  );
}

/**
 * Sets the model that turns questions into vectors. The database does not say which model made the
 * vectors, so the user names it and the server checks it on some of the texts.
 */
export function ModelSetup({
  dataset,
  jobs,
  taken,
  onClose,
}: {
  dataset: StoredDataset;
  jobs: Jobs;
  /** The names of the datasets that are here already. */
  taken: readonly string[];
  /** Set when the dataset has a question model already, and keeps it unless another one passes. */
  onClose?: () => void;
}) {
  const fits = dataset.dim === BGE_M3_DIM;
  const [way, setWay] = useState<Way>(fits ? "bge" : "own");
  const ways: { way: Way; name: string }[] = [
    { way: "bge", name: "BGE-M3" },
    { way: "own", name: "Another model" },
    { way: "new", name: "I do not know" },
  ];
  return (
    <section className="card step" aria-label="Question model">
      <h2>Which model made these vectors?</h2>
      <p className="note">
        A question works only with the model that made your vectors. The tool makes vectors from some of your texts
        again and compares them with yours. If they match, you can ask questions.
      </p>
      <div className="segmented" role="group" aria-label="the model that made the vectors">
        {ways.map((w) => (
          <button key={w.way} type="button" aria-pressed={w.way === way} onClick={() => setWay(w.way)}>
            {w.name}
          </button>
        ))}
      </div>
      {way === "bge" &&
        (fits ? (
          <>
            <p className="note">
              The model runs on this computer, and your texts stay here. The first use downloads it once, 586 MB.
            </p>
            <StartJob jobs={jobs} body={() => checkModel(dataset.name)}>
              Check BGE-M3
            </StartJob>
          </>
        ) : (
          <p>
            It was not BGE-M3. BGE-M3 gives {BGE_M3_DIM.toLocaleString("en-US")} numbers for each text, and your
            vectors have {dataset.dim.toLocaleString("en-US")}.
          </p>
        ))}
      {way === "own" && <Own dataset={dataset} jobs={jobs} />}
      {way === "new" && <NewVectors dataset={dataset} jobs={jobs} taken={taken} />}
      {onClose && (
        <button type="button" className="button" onClick={onClose}>
          Keep the model in use
        </button>
      )}
    </section>
  );
}
