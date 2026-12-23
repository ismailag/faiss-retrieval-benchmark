import { useState } from "react";
import type { QuestionModel, StoredDataset } from "../api";

/** What happens with the question: nothing yet, its search runs, or its answer is on screen. */
export type AskState = "idle" | "searching" | "answered";

const ANSWERED =
  "The query point shows about where your question lies. The search uses its full vector, not its place on the map. Click the map to search from a spot again.";

/** What happens with the question, and where it goes: it can leave this computer. */
function status(state: AskState, { name, host }: QuestionModel): string {
  if (state === "answered") return ANSWERED;
  if (host === null) {
    return state === "idle"
      ? "The server turns your question into a vector with BGE-M3 and searches the texts. Nothing leaves this computer."
      : "Searching… The first question takes longer: the server loads the model.";
  }
  return state === "idle"
    ? `Your question goes to ${host}, where ${name} turns it into a vector. The search itself runs on this computer.`
    : `Searching… Your question went to ${host} first.`;
}

/** Why a dataset takes no questions, and how to get there: a command or another dataset. */
function Blocked({
  dataset,
  askable,
  onSwitch,
}: {
  dataset: StoredDataset;
  askable: readonly string[];
  onSwitch: (name: string) => void;
}) {
  return (
    <>
      <p>
        {dataset.has_text
          ? `${dataset.name} takes no questions yet: it is not known which model made its vectors, and a question can only be compared with vectors of its own model.`
          : `${dataset.name} takes no questions: it holds no text to search for an answer.`}
      </p>
      {askable.length > 0 && (
        <p className="ask-switch">
          {askable.map((name) => (
            <button key={name} type="button" onClick={() => onSwitch(name)}>
              Switch to {name}
            </button>
          ))}
        </p>
      )}
      {dataset.has_text && (
        <>
          <p className="note">
            If BGE-M3 made them, check it once: <code>vecbench model check --dataset {dataset.name}</code>. For your
            own model, add <code>--url</code> and <code>--model</code>.
          </p>
          <p className="note">
            To make new BGE-M3 vectors from its texts:{" "}
            <code>
              vecbench data embed --from {dataset.name} --name {dataset.name}-bge
            </code>
          </p>
        </>
      )}
    </>
  );
}

/**
 * The question field of a stored dataset. It works when the model that made the vectors is known;
 * on any other dataset it stays in place, switched off, and says why.
 */
export function AskBox({
  dataset,
  askable,
  asked,
  state,
  warning,
  outcome,
  onAsk,
  onSwitch,
}: {
  dataset: StoredDataset;
  /** The names of the datasets that take questions. */
  askable: readonly string[];
  /** The question on screen; null while the query is a spot on the map. */
  asked: string | null;
  state: AskState;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
  /** What the approximate search lost for this question, in one line. */
  outcome?: string;
  onAsk: (question: string) => void;
  onSwitch: (name: string) => void;
}) {
  const [draft, setDraft] = useState(asked ?? "");
  const question = draft.trim();
  const model = dataset.question_model;
  return (
    <form
      className="card ask"
      onSubmit={(event) => {
        event.preventDefault();
        if (question) onAsk(question);
      }}
    >
      <label htmlFor="question">Ask the map</label>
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
      <div role="status">
        {state === "answered" && warning && <p className="ask-warning">{warning}</p>}
        {state === "answered" && outcome && (
          <p>
            {outcome} <a href="#texts">Read the texts</a>
          </p>
        )}
        {model ? (
          <p className="note">{status(state, model)}</p>
        ) : (
          <Blocked dataset={dataset} askable={askable} onSwitch={onSwitch} />
        )}
      </div>
    </form>
  );
}
