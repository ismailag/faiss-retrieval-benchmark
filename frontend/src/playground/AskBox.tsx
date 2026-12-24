import { useState } from "react";
import { type QuestionModel, type StoredDataset, api } from "../api";
import { Waiting } from "../waiting";
import { TextField } from "../workspace/fields";

/**
 * What happens with the question: nothing yet, it waits for the map it is drawn on, its search
 * runs, or its answer is on screen.
 */
export type AskState = "idle" | "drawing" | "searching" | "answered";

const ANSWERED =
  "The query point on the map shows about where your question lies. The search uses its full vector, not its place on the map.";
const DRAWING =
  "The map of this data is drawn first: about 10 to 40 s the first time. Then your question is searched.";

/** What happens with the question, and where it goes: it can leave this computer. */
function status(state: AskState, { name, host }: QuestionModel): string {
  if (state === "answered") return ANSWERED;
  const goes =
    host === null
      ? "The server turns your question into a vector with BGE-M3 and searches the texts. Nothing leaves this computer."
      : `Your question goes to ${host}, where ${name} turns it into a vector. The search itself runs on this computer.`;
  if (state === "idle") return goes;
  if (state === "drawing") return DRAWING;
  return host === null
    ? "Searching… The first question takes longer: the server loads the model."
    : `Searching… Your question went to ${host} first.`;
}

/** Why a dataset takes no questions. */
function blocked({ name, has_text }: StoredDataset): string {
  return has_text
    ? `${name} takes no questions yet. First set the model that made its vectors.`
    : `${name} holds no text, so there is no answer to search for. Click the map to search from a spot.`;
}

/** Gives the key of the user's own model again: the server keeps it in memory only. */
function KeyAgain({ dataset, host, onGiven }: { dataset: string; host: string; onGiven: () => void }) {
  const [key, setKey] = useState("");
  const [error, setError] = useState<string>();
  return (
    <form
      className="fields"
      onSubmit={(event) => {
        event.preventDefault();
        api.giveModelKey(dataset, key.trim()).then(
          () => {
            setError(undefined);
            onGiven();
          },
          (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)),
        );
      }}
    >
      <TextField
        label={`API key for ${host}, if it needs one`}
        value={key}
        onChange={setKey}
        secret
        hint={error ?? "The server forgets the key when it restarts."}
      />
      <button type="submit" className="button" disabled={!key.trim()}>
        Use this key and ask again
      </button>
    </form>
  );
}

/**
 * The question field of a stored dataset. It works when the model that made the vectors is known;
 * on any other dataset it stays in place, switched off, and says why.
 */
export function AskBox({
  dataset,
  state,
  warning,
  error,
  onAsk,
  onChangeModel,
}: {
  dataset: StoredDataset;
  state: AskState;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
  /** Why the last question got no answer. */
  error?: string;
  onAsk: (question: string) => void;
  onChangeModel: () => void;
}) {
  const [draft, setDraft] = useState("");
  const question = draft.trim();
  const model = dataset.question_model;
  const says = model ? status(state, model) : blocked(dataset);
  const waits = state === "drawing" || state === "searching";
  return (
    <section className="card ask">
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (question) onAsk(question);
        }}
      >
        <label htmlFor="question">Ask your data a question</label>
        <div className="ask-row">
          <input
            id="question"
            type="text"
            autoComplete="off"
            placeholder={model ? "Type a question and press Enter" : "Not available for this dataset"}
            disabled={!model}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
          />
          <button type="submit" disabled={!question || !model}>
            Ask
          </button>
        </div>
      </form>
      <div role="status">
        {error && <p className="ask-warning">No answer: {error}</p>}
        {state === "answered" && warning && <p className="ask-warning">{warning}</p>}
        <p className="note">{waits ? <Waiting>{says}</Waiting> : says}</p>
      </div>
      {error && model && model.host !== null && (
        <KeyAgain dataset={dataset.name} host={model.host} onGiven={() => onAsk(question)} />
      )}
      {model && (
        <button type="button" className="quiet" onClick={onChangeModel}>
          Use another question model
        </button>
      )}
    </section>
  );
}
