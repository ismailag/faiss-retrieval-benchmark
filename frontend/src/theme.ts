/**
 * Every color of the web app, in one place: navy surfaces, text inks, the benchmark chart
 * series and the playground's semantic colors. `applyTheme` writes them as CSS custom
 * properties (`surface2` becomes `--surface-2`), so styles/base.css, the ECharts options and the
 * WebGL shaders all read these values and none repeats a hex code.
 *
 * Chart series: the validated hues of the published charts (src/vecbench/report.py, dark mode);
 * they pass the palette checks on the navy card surface as well. Semantic colors are always
 * shown with a shape and a text label, never alone: correct = filled circle, missed = hollow
 * ring, approx-only = diamond.
 */
export interface Palette {
  /** Page background. */
  page: string;
  /** Cards and the vector-space panels. */
  surface: string;
  /** Raised controls, hovered rows, pressed toggles. */
  surface2: string;
  /** Thin borders and separators. */
  line: string;
  /** Borders that must stay visible (inputs, focused controls). */
  lineStrong: string;
  ink: string;
  ink2: string;
  ink3: string;
  /** Interactive accents: sliders, focus rings, active toggles. */
  accent: string;
  /** Chart grid lines and axes. */
  grid: string;
  axis: string;
  series: readonly [string, string, string];
  /** The query point. */
  query: string;
  /** Dataset vectors. */
  vector: string;
  /** Vectors in an IVF cell that the search scanned. */
  vectorScanned: string;
  /** In both result lists (and every true neighbor in the exact view). */
  correct: string;
  /** A true neighbor that the approximate search did not return. */
  missed: string;
  /** Returned by the approximate search, but not a true neighbor. */
  approxOnly: string;
  /** The search sphere (3-D) or circle (2-D). */
  sphere: string;
  /** IVF cell centers. */
  centroid: string;
  /** Floor grid of the vector space. */
  floor: string;
  /** The XYZ orientation indicator, in the usual red, green, blue order. */
  axisX: string;
  axisY: string;
  axisZ: string;
}

export const palette: Palette = {
  page: "#050d1b",
  surface: "#0a1528",
  surface2: "#12203a",
  line: "rgba(148, 172, 224, 0.12)",
  lineStrong: "rgba(148, 172, 224, 0.24)",
  ink: "#e6ecf7",
  ink2: "#8e9dba",
  ink3: "#5d6d8e",
  accent: "#65dff5",
  grid: "#16243d",
  axis: "#2a3a58",
  series: ["#338ced", "#e76624", "#00a888"],
  query: "#fff4dc",
  vector: "#648bff",
  vectorScanned: "#a9bcff",
  correct: "#5debb2",
  missed: "#ff6868",
  approxOnly: "#ffcf60",
  sphere: "#65dff5",
  centroid: "#c7d2ec",
  floor: "#7f9be0",
  axisX: "#e5787a",
  axisY: "#78c99a",
  axisZ: "#7896e8",
};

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
  for (const [name, value] of Object.entries(palette)) {
    if (typeof value !== "string") continue;
    const property = name.replace(/[A-Z0-9]/g, (c) => `-${c.toLowerCase()}`);
    root.style.setProperty(`--${property}`, value);
  }
}
