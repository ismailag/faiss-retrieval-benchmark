import type { ReactNode } from "react";

/** The icons of the page around the map. They only stand next to words, so they have no name. */
function Icon({ size, children }: { size: number; children: ReactNode }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {children}
    </svg>
  );
}

export const SearchIcon = () => (
  <Icon size={22}>
    <circle cx={10.5} cy={10.5} r={6.75} />
    <path d="M15.6 15.6 21 21" />
  </Icon>
);

/** The key that sends a question. */
export const ReturnIcon = () => (
  <Icon size={18}>
    <path d="M19 6v5.5a2 2 0 0 1-2 2H5.5" />
    <path d="m9 10-3.5 3.5L9 17" />
  </Icon>
);

export const DatabaseIcon = () => (
  <Icon size={22}>
    <ellipse cx={12} cy={5.5} rx={7.5} ry={2.75} />
    <path d="M4.5 5.5v13c0 1.5 3.4 2.75 7.5 2.75s7.5-1.25 7.5-2.75v-13" />
    <path d="M4.5 12c0 1.5 3.4 2.75 7.5 2.75s7.5-1.25 7.5-2.75" />
  </Icon>
);

/** x, y and radius of the dots of the mark: a query in the middle of its neighbors. */
const DOTS = [
  [12, 12, 2.5],
  [12, 4.4, 1.8],
  [12, 19.6, 1.8],
  [4.4, 12, 1.8],
  [19.6, 12, 1.8],
  [6.7, 6.7, 1.35],
  [17.3, 6.7, 1.35],
  [6.7, 17.3, 1.35],
  [17.3, 17.3, 1.35],
] as const;

export const Logo = () => (
  <svg className="logo" width={26} height={26} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    {DOTS.map(([x, y, r]) => (
      <circle key={`${x} ${y}`} cx={x} cy={y} r={r} />
    ))}
  </svg>
);
