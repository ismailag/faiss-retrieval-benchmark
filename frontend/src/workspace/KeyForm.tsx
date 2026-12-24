import { useState } from "react";
import { TextField } from "./fields";

/** Gives a key to the server again: it keeps keys in memory only, so a restart forgets them. */
export function KeyForm({
  host,
  give,
  onGiven,
  children,
}: {
  host: string;
  give: (key: string) => Promise<void>;
  onGiven: () => void;
  /** What the button says. */
  children: string;
}) {
  const [key, setKey] = useState("");
  const [error, setError] = useState<string>();
  return (
    <form
      className="fields"
      onSubmit={(event) => {
        event.preventDefault();
        give(key.trim()).then(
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
        {children}
      </button>
    </form>
  );
}
