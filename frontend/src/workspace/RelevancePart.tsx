import { useState } from "react";
import { RELEVANT } from "../playground/relevance";
import { Skeleton } from "../waiting";
import { TextField } from "./fields";
import type { RelevanceState } from "./useRelevance";

/** What the closed part says: if it is on, and how many chunks left this computer for the last answer. */
export function relevanceLine({ on, ratings, nSent }: RelevanceState): string {
  if (!on) return "Off";
  if (ratings?.error !== undefined) return "No answer";
  return ratings?.complete ? `On · ${nSent} of ${ratings.relevance.size} chunks sent` : "On";
}

/** Gives the account to the server. The page forgets the token as soon as the server has it. */
function AccountForm({
  accountId,
  onAccountId,
  give,
  children,
}: {
  accountId: string;
  onAccountId: (accountId: string) => void;
  give: RelevanceState["giveAccount"];
  /** What the button says. */
  children: string;
}) {
  const [token, setToken] = useState("");
  const [error, setError] = useState<string>();
  return (
    <form
      className="fields"
      onSubmit={(event) => {
        event.preventDefault();
        give(accountId, token).then(
          () => {
            setToken("");
            setError(undefined);
          },
          (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)),
        );
      }}
    >
      <TextField label="Cloudflare account ID" value={accountId} onChange={onAccountId} />
      <TextField
        label="API token"
        value={token}
        onChange={setToken}
        secret
        hint={
          error === undefined ? (
            "Its permissions: Workers AI - Read and Workers AI - Edit. The server forgets both when it restarts."
          ) : (
            <span className="problem">{error}</span>
          )
        }
      />
      <button type="submit" className="button" disabled={!accountId.trim() || !token.trim()}>
        {children}
      </button>
    </form>
  );
}

/**
 * The switch for the relevance of the chunks, in the settings of the search. It says what leaves
 * this computer before anything does.
 */
export function RelevancePart({
  relevance,
  onShowMap,
}: {
  relevance: RelevanceState;
  /** Show the view of the map that can have these colors. */
  onShowMap: () => void;
}) {
  const { status, ready, on, turn, unasked, giveAccount, ratings, colored, setColored, open, setOpen } = relevance;
  // It stays here after an error: mostly only the token is wrong.
  const [accountId, setAccountId] = useState("");
  const failed = ratings?.error !== undefined;
  return (
    <details
      className="more"
      open={open}
      onToggle={(event) => {
        const part = event.currentTarget;
        setOpen(part.open);
        // The last part of a list that scrolls: what it says must not stay under the edge.
        if (part.open) part.scrollIntoView({ block: "nearest" });
      }}
    >
      <summary>
        Relevance
        <span className="note">{relevanceLine(relevance)}</span>
      </summary>
      <div className="more-body">
        {status ? (
          <>
            <p className="note">
              <strong>Your question and the found chunks go to {status.provider}</strong> ({status.host}): with every
              question, and again for new chunks when you change a setting.
            </p>
            <p className="note">
              The model {status.model.split("/").at(-1)} predicts how relevant each chunk is, from 0 to 1. It was made
              for English and Chinese, and reads only the start of a long chunk.
            </p>
            {!ready || failed ? (
              <AccountForm accountId={accountId} onAccountId={setAccountId} give={giveAccount}>
                {on ? "Use this account" : "Turn on"}
              </AccountForm>
            ) : (
              // Not over the form: it would push the button out of sight.
              on && (
                <p className="note">
                  This is a prediction, not the truth. It changes no search result. From {RELEVANT.toFixed(2)} on, this
                  page calls a chunk relevant: a choice, not a measured limit.
                </p>
              )
            )}
            {on && unasked && <p className="note">It starts with your next question.</p>}
            {on && !unasked && (
              <button
                type="button"
                className="button"
                aria-pressed={colored}
                title="In the view Projection. Compare keeps its own colors."
                onClick={() => {
                  setColored(!colored);
                  if (!colored) onShowMap();
                }}
              >
                Color the map by relevance
              </button>
            )}
            {(on || ready) && (
              <button type="button" className="button" onClick={() => turn(!on)}>
                {on ? "Turn off" : "Turn on"}
              </button>
            )}
          </>
        ) : (
          <Skeleton rows={3} />
        )}
      </div>
    </details>
  );
}
