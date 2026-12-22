import { palette } from "../../theme";

/** Small pieces every vector-space view shows: the axis indicator and the toolbar icons. */

const AXES = [
  { name: "x", color: palette.axisX },
  { name: "y", color: palette.axisY },
  { name: "z", color: palette.axisZ },
] as const;

export function Axes({ refTo }: { refTo: (element: SVGSVGElement | null) => void }) {
  return (
    <svg ref={refTo} className="space-axes" viewBox="0 0 56 56" aria-hidden="true">
      {AXES.map(({ name, color }) => (
        <g key={name} data-axis={name}>
          <line x1={28} y1={28} x2={28} y2={28} stroke={color} strokeWidth={1.6} strokeLinecap="round" />
          <text fill={color} textAnchor="middle">
            {name.toUpperCase()}
          </text>
        </g>
      ))}
      <circle cx={28} cy={28} r={1.8} fill={palette.ink2} />
    </svg>
  );
}

export const ICON = { width: 15, height: 15, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: 1.4 };

export const FocusIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <circle cx={8} cy={8} r={2} />
    <path d="M8 1.5v2.5M8 12v2.5M1.5 8H4M12 8h2.5" strokeLinecap="round" />
  </svg>
);

export const ResetIcon = () => (
  <svg {...ICON} aria-hidden="true">
    <path d="M3 8a5 5 0 109-3" strokeLinecap="round" />
    <path d="M12.5 2v3.2H9.3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);
