import { useState } from "react";
import { type QuestionModel, type StoredDataset, api } from "../api";
import { ReturnIcon, SearchIcon } from "../icons";
import { Waiting } from "../waiting";
import { KeyForm } from "../workspace/KeyForm";

/** What happens with the question: nothing yet, its search runs, or its answer is on screen. */
export type AskState = "idle" | "searching" | "answered";

/** What happens with the question, and where it goes: it can leave this computer, for two reasons. */
function status(state: AskState, { name, host }: QuestionModel, rater: string | undefined): string {
  if (state === "searching") {
    return host === null
      ? "Searching… The first question takes longer: the server loads the model."
      : `Searching… Your question went to ${host} first.`;
  }
  const leaves: string[] = [];
  if (host !== null) {
    leaves.push(
      `Your question goes to ${host}, where ${name} turns it into a vector: with each search, again when you change a setting, and when the map is ready.`,
    );
  }
  if (rater !== undefined) leaves.push(`Your question and the found chunks go to ${rater}, which rates them.`);
  if (leaves.length === 0) return "Nothing leaves this computer.";
  return [...leaves, "The search itself runs on this computer."].join(" ");
}

/** Why a dataset takes no questions. */
function blocked({ name, has_text }: StoredDataset): string {
  return has_text
    ? `${name} takes no questions yet. First set the model that made its vectors.`
    : `${name} holds no text, so it takes no questions. To search, pick a dot on the map, or click any spot in Compare.`;
}

/**
 * The search field of a stored dataset. It works when the model that made the vectors is known; on
 * any other dataset it stays in place, switched off, and says why.
 */
export function AskBox({
  dataset,
  state,
  rater,
  error,
  onAsk,
  onChangeModel,
}: {
  dataset: StoredDataset;
  state: AskState;
  /** Where the question and the found chunks go to be rated, if anywhere. */
  rater?: string;
  /** Why the last question got no answer. */
  error?: string;
  onAsk: (question: string) => void;
  onChangeModel: () => void;
}) {
  const [draft, setDraft] = useState("");
  const question = draft.trim();
  const model = dataset.question_model;
  const says = model ? status(state, model, rater) : blocked(dataset);
  return (
    <div className="ask">
      <form
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          if (question) onAsk(question);
        }}
      >
        <label htmlFor="question" className="hidden-label">
          Search {dataset.name}
        </label>
        <SearchIcon />
        <input
          id="question"
          type="text"
          autoComplete="off"
          placeholder={model ? "Type a question or a few words" : "Not available for this dataset"}
          disabled={!model}
          // The browser asks for a question when there is none, so the button never looks switched off.
          required
          pattern=".*\S.*"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" className="button primary" disabled={!model}>
          Search
          <ReturnIcon />
        </button>
      </form>
      <div className="ask-status">
        <div role="status">
          {error && <p className="problem">No answer: {error}</p>}
          <p className="note">{state === "searching" ? <Waiting>{says}</Waiting> : says}</p>
        </div>
        {model && (
          <button type="button" className="quiet" onClick={onChangeModel}>
            Change question model
          </button>
        )}
      </div>
      {error && model && model.host !== null && (
        <KeyForm host={model.host} give={(key) => api.giveModelKey(dataset.name, key)} onGiven={() => onAsk(question)}>
          Use this key and ask again
        </KeyForm>
      )}
    </div>
  );
}
