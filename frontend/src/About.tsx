import { type ReactNode, useRef } from "react";

/**
 * Explanations that open over the page from a short line, so they take no space and move nothing.
 * Escape and a click elsewhere close them.
 */
export function About({ title, children }: { title: ReactNode; children: ReactNode }) {
  const details = useRef<HTMLDetailsElement>(null);
  const close = () => {
    if (details.current) details.current.open = false;
  };
  return (
    <details
      className="about"
      ref={details}
      onKeyDown={(event) => {
        if (event.key === "Escape") close();
      }}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) close();
      }}
    >
      <summary>{title}</summary>
      {/* Takes the focus, so that a click into the text does not close it. */}
      <div className="about-body" tabIndex={-1}>
        {children}
      </div>
    </details>
  );
}
