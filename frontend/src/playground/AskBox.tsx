import { useState } from "react";
import type { QuestionModel, StoredDataset } from "../api";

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

/** Why a dataset takes no questions, and how to get there. */
function Blocked({ dataset }: { dataset: StoredDataset }) {
  if (!dataset.has_text) {
    return (
      <p className="note">
        {dataset.name} holds no text, so there is no answer to search for. Click the map to search from a spot.
      </p>
    );
  }
  return (
    <>
      <p>
        {dataset.name} takes no questions yet: it is not known which model made its vectors, and a question can only
        be compared with vectors of its own model.
      </p>
      <p className="note">
        If BGE-M3 made them, check it once: <code>vecbench model check --dataset {dataset.name}</code>. For your own
        model, add <code>--url</code> and <code>--model</code>.
      </p>
      <p className="note">
        To make new BGE-M3 vectors from its texts:{" "}
        <code>
          vecbench data embed --from {dataset.name} --name {dataset.name}-bge
        </code>
      </p>
    </>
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
}: {
  dataset: StoredDataset;
  state: AskState;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
  /** Why the last question got no answer. */
  error?: string;
  onAsk: (question: string) => void;
}) {
  const [draft, setDraft] = useState("");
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
      <div role="status">
        {error && <p className="ask-warning">No answer: {error}</p>}
        {state === "answered" && warning && <p className="ask-warning">{warning}</p>}
        {model ? <p className="note">{status(state, model)}</p> : <Blocked dataset={dataset} />}
      </div>
    </form>
  );
}
