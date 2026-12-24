import { type ReactNode, useId } from "react";

/** A labelled text field of a form. */
export function TextField({
  label,
  value,
  onChange,
  secret = false,
  placeholder,
  hint,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  /** A key: shown as dots, and the browser is asked not to fill in a saved password. */
  secret?: boolean;
  placeholder?: string;
  hint?: ReactNode;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type={secret ? "password" : "text"}
        autoComplete={secret ? "new-password" : "off"}
        spellCheck={false}
        placeholder={placeholder}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
      {hint && <p className="note">{hint}</p>}
    </div>
  );
}

/** A labelled list to pick one value from. */
export function PickField({
  label,
  value,
  options,
  onChange,
  empty,
  hint,
}: {
  label: string;
  value: string;
  options: readonly { value: string; name: string }[];
  onChange: (value: string) => void;
  /** What the list says while nothing is picked; without it, something always is. */
  empty?: string;
  hint?: ReactNode;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(event) => onChange(event.target.value)}>
        {empty !== undefined && <option value="">{empty}</option>}
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.name}
          </option>
        ))}
      </select>
      {hint && <p className="note">{hint}</p>}
    </div>
  );
}

const LOCAL = /^(localhost|127(\.\d+){3}|\[::1\])$/;

/** True for an address that sends a key in readable form over a network. */
export function sendsKeyInTheOpen(url: string): boolean {
  if (!URL.canParse(url)) return false;
  const { protocol, hostname } = new URL(url);
  return protocol === "http:" && !LOCAL.test(hostname);
}

/** The warning next to a key for such an address. */
export const OPEN_KEY = "This address starts with http://, so others on the network can read your key. Use https:// if you can.";
