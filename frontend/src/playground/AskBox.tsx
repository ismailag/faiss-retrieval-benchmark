import { useState } from "react";
import { type QuestionModel, type StoredDataset, api } from "../api";
import { Waiting } from "../waiting";
import { KeyForm } from "../workspace/KeyForm";

/** What happens with the question: nothing yet, its search runs, or its answer is on screen. */
export type AskState = "idle" | "searching" | "answered";

/** What happens with the question, and where it goes: it can leave this computer. */
function status(state: AskState, { name, host }: QuestionModel): string {
  if (state === "searching") {
    return host === null
      ? "Searching… The first question takes longer: the server loads the model."
      : `Searching… Your question went to ${host} first.`;
  }
  return host === null
    ? "Nothing leaves this computer."
    : `Your question goes to ${host}, where ${name} turns it into a vector. The search itself runs on this computer.`;
}

/** Why a dataset takes no questions. */
function blocked({ name, has_text }: StoredDataset): string {
  return has_text
    ? `${name} takes no questions yet. First set the model that made its vectors.`
    : `${name} holds no text, so it takes no questions. To search, click a spot on the map.`;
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
        <p className="note">{state === "searching" ? <Waiting>{says}</Waiting> : says}</p>
      </div>
      {error && model && model.host !== null && (
        <KeyForm host={model.host} give={(key) => api.giveModelKey(dataset.name, key)} onGiven={() => onAsk(question)}>
          Use this key and ask again
        </KeyForm>
      )}
      {model && (
        <button type="button" className="quiet" onClick={onChangeModel}>
          Use another question model
        </button>
      )}
    </section>
  );
}
