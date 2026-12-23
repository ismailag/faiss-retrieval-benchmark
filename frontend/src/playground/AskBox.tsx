import { useState } from "react";

/** What happens with the question: nothing yet, its search runs, or its answer is on screen. */
export type AskState = "idle" | "searching" | "answered";

const STATUS: Record<AskState, string> = {
  idle: "The server turns your question into a vector with BGE-M3 and searches the texts. Nothing leaves this computer.",
  searching: "Searching… The first question takes longer: the server loads the model.",
  answered:
    "The query point shows about where your question lies. The search uses its full vector, not its place on the map. Click the map to search from a spot again.",
};

/** A question field for a dataset whose vectors are from the server's embedding model. */
export function AskBox({
  asked,
  state,
  warning,
  outcome,
  onAsk,
}: {
  /** The question on screen; null while the query is a spot on the map. */
  asked: string | null;
  state: AskState;
  /** Set when the texts may hold no answer to this question. */
  warning?: string;
  /** What the approximate search lost for this question, in one line. */
  outcome?: string;
  onAsk: (question: string) => void;
}) {
  const [draft, setDraft] = useState(asked ?? "");
  const question = draft.trim();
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
          placeholder="Type a question and press Enter"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" disabled={!question}>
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
        <p className="note">{STATUS[state]}</p>
      </div>
    </form>
  );
}
