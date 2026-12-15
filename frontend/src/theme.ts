import { useEffect, useState } from "react";

/**
 * Chart colors. Same validated palette as the README charts (src/vecbench/report.py):
 * series hues pass the all-pairs color-vision checks in both modes; status colors are fixed
 * and always shown with a shape and a text label, never alone.
 */
export interface Palette {
  surface: string;
  ink: string;
  ink2: string;
  grid: string;
  axis: string;
  point: string;
  series: readonly [string, string, string];
  good: string;
  warning: string;
  critical: string;
}

const DARK: Palette = {
  surface: "#191919",
  ink: "#efefef",
  ink2: "#9c9c9c",
  grid: "#303030",
  axis: "#474747",
  point: "rgba(156, 156, 156, 0.35)",
  series: ["#338ced", "#e76624", "#00a888"],
  good: "#0aac23",
  warning: "#fbb315",
  critical: "#dc3c3d",
};

const LIGHT: Palette = {
  surface: "#ffffff",
  ink: "#191919",
  ink2: "#666666",
  grid: "#e7e7e7",
  axis: "#c2c2c2",
  point: "rgba(102, 102, 102, 0.3)",
  series: ["#257de0", "#f47230", "#00b894"],
  good: "#0aac23",
  warning: "#fbb315",
  critical: "#dc3c3d",
};

const LIGHT_QUERY = "(prefers-color-scheme: light)";

/** The palette for the viewer's color scheme, updated when the OS setting changes. */
export function usePalette(): Palette {
  const [light, setLight] = useState(() => window.matchMedia(LIGHT_QUERY).matches);
  useEffect(() => {
    const media = window.matchMedia(LIGHT_QUERY);
    const update = () => setLight(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return light ? LIGHT : DARK;
}
