import { describe, expect, it } from "vitest";
import { applyTheme, aurora, palette, scene } from "./theme";

/** The colors of the vector space before the workspace got its own theme. They must not move. */
const MAP_COLORS = {
  page: "#050d1b",
  surface: "#0a1528",
  surface2: "#12203a",
  line: "rgba(148, 172, 224, 0.12)",
  lineStrong: "rgba(148, 172, 224, 0.24)",
  ink: "#e6ecf7",
  ink2: "#8e9dba",
  ink3: "#5d6d8e",
  accent: "#65dff5",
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

/** Contrast ratio of two hex colors, as WCAG 2 defines it. */
function contrast(a: string, b: string): number {
  const luminance = (hex: string) => {
    const [r = 0, g = 0, b = 0] = [1, 3, 5]
      .map((i) => Number.parseInt(hex.slice(i, i + 2), 16) / 255)
      .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const [low = 0, high = 0] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}

describe("theme", () => {
  it("keeps every color of the vector space", () => {
    expect(scene).toEqual(MAP_COLORS);
    expect(aurora.map((stop) => stop.color)).toEqual(["#5a2be0", "#3d72ff", "#25c3f7", "#35e6c4", "#c4ffdd"]);
  });

  it("keeps text readable on every surface of the workspace", () => {
    for (const surface of [palette.page, palette.surface, palette.surface2]) {
      for (const ink of [palette.ink, palette.ink2, palette.ink3, palette.accent]) {
        expect(contrast(ink, surface), `${ink} on ${surface}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("writes the workspace colors and the map colors under different names", () => {
    const written = new Map<string, string>();
    const root = { style: { setProperty: (name: string, value: string) => written.set(name, value) } };
    applyTheme(root as unknown as HTMLElement);
    expect(written.get("--surface-2")).toBe(palette.surface2);
    expect(written.get("--scene-surface-2")).toBe(scene.surface2);
    expect(written.get("--scene-approx-only")).toBe(scene.approxOnly);
  });
});
