/**
 * Every color of the web app, in one place. `palette` is the workspace: graphite surfaces, text
 * inks, one accent and the benchmark charts. `scene` is the vector space, which has its own dark
 * blue ground: its dots add their light to it, so another ground would change their colors.
 * `applyTheme` writes both as CSS custom properties (`surface2` becomes `--surface-2`, and
 * `--scene-surface-2` for the map), so the styles, the ECharts options and the WebGL shaders all
 * read these values and none repeats a hex code.
 *
 * Chart series: the validated hues of the published charts (src/vecbench/report.py, dark mode);
 * they pass the palette checks on the graphite surface as well.
 */
export interface Palette {
  /** Page background. */
  page: string;
  /** Panels: the top bar and the inspector. */
  surface: string;
  /** Raised controls, hovered rows, pressed toggles. */
  surface2: string;
  /** Thin separators. */
  line: string;
  /** Borders that must stay visible (inputs, buttons). */
  lineStrong: string;
  ink: string;
  ink2: string;
  ink3: string;
  /** Interactive accents: the main action, active states, selected rows, focus rings. */
  accent: string;
  /** Chart grid lines and axes. */
  grid: string;
  axis: string;
  series: readonly [string, string, string];
}

export const palette: Palette = {
  page: "#101113",
  surface: "#17181b",
  surface2: "#202125",
  line: "#2b2d31",
  lineStrong: "#44474f",
  ink: "#e8e9eb",
  ink2: "#93969f",
  ink3: "#868993",
  accent: "#a3e6c5",
  grid: "#26282c",
  axis: "#44474f",
  series: ["#338ced", "#e76624", "#00a888"],
};

/**
 * The colors of the vector space and of what lies on it. The semantic ones are always shown with a
 * shape and a text label, never alone: correct = filled circle, missed = hollow ring, approx-only =
 * diamond. The result list uses the same ones, so a chunk and its mark match.
 */
export const scene = {
  page: "#050d1b",
  surface: "#0a1528",
  surface2: "#12203a",
  line: "rgba(148, 172, 224, 0.12)",
  lineStrong: "rgba(148, 172, 224, 0.24)",
  ink: "#e6ecf7",
  ink2: "#8e9dba",
  ink3: "#5d6d8e",
  accent: "#65dff5",
  /** The query point. */
  query: "#fff4dc",
  /** Dataset vectors. */
  vector: "#648bff",
  /** Vectors in an IVF cell that the search scanned. */
  vectorScanned: "#a9bcff",
  /** In both result lists (and every true neighbor in the exact view). */
  correct: "#5debb2",
  /** A true neighbor that the approximate search did not return. */
  missed: "#ff6868",
  /** Returned by the approximate search, but not a true neighbor. */
  approxOnly: "#ffcf60",
  /** The search sphere (3-D) or circle (2-D). */
  sphere: "#65dff5",
  /** IVF cell centers. */
  centroid: "#c7d2ec",
  /** Floor grid of the vector space. */
  floor: "#7f9be0",
  /** The XYZ orientation indicator, in the usual red, green, blue order. */
  axisX: "#e5787a",
  axisY: "#78c99a",
  axisZ: "#7896e8",
} as const;

/**
 * The Aurora scale of the projection view: how much of a vector's neighborhood its map keeps, from
 * 0 (none) to 1 (all). The scale is the same for every k and every map. It gets lighter all the
 * way, so the order also reads without hue. The shader and the legend both mix neighboring stops
 * linearly in sRGB, so a dot has exactly its legend color.
 */
export const aurora: readonly { at: number; color: string }[] = [
  { at: 0, color: "#5a2be0" },
  { at: 0.3, color: "#3d72ff" },
  { at: 0.6, color: "#25c3f7" },
  { at: 0.8, color: "#35e6c4" },
  { at: 1, color: "#c4ffdd" },
];

/** The Aurora scale as a CSS gradient, from left to right. */
export const auroraGradient = `linear-gradient(90deg, ${aurora.map((s) => `${s.color} ${s.at * 100}%`).join(", ")})`;

/** Write every color as a CSS custom property on the root element. */
export function applyTheme(root: HTMLElement): void {
  for (const [prefix, colors] of [
    ["--", palette],
    ["--scene-", scene],
  ] as const) {
    for (const [name, value] of Object.entries(colors)) {
      if (typeof value !== "string") continue;
      root.style.setProperty(prefix + name.replace(/[A-Z0-9]/g, (c) => `-${c.toLowerCase()}`), value);
    }
  }
}
