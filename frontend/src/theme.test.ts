import { describe, expect, it } from "vitest";
import { applyTheme, aurora, auroraColor, palette, scene } from "./theme";

/** The colors of the dots and of what marks them, from before the redesign. They must not move. */
const MARK_COLORS = {
  query: "#fff4dc",
  vector: "#648bff",
  vectorScanned: "#a9bcff",
  unscored: "#5d6d8e",
  correct: "#5debb2",
  missed: "#ff6868",
  approxOnly: "#ffcf60",
  sphere: "#65dff5",
  centroid: "#c7d2ec",
  axisX: "#e5787a",
  axisY: "#78c99a",
  axisZ: "#7896e8",
};

const channels = (hex: string) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));

/** Relative luminance of a hex color, as WCAG 2 defines it. */
function luminance(hex: string): number {
  const [r = 0, g = 0, b = 0] = channels(hex)
    .map((v) => v / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Contrast ratio of two hex colors, as WCAG 2 defines it. */
function contrast(a: string, b: string): number {
  const [low = 0, high = 0] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}

describe("theme", () => {
  it("keeps every color of the dots and their marks", () => {
    expect(scene).toMatchObject(MARK_COLORS);
    expect(aurora.map((stop) => stop.color)).toEqual(["#5a2be0", "#3d72ff", "#25c3f7", "#35e6c4", "#c4ffdd"]);
  });

  it("keeps text readable on every surface of the workspace", () => {
    for (const surface of [palette.page, palette.surface, palette.surface2, palette.raised]) {
      for (const ink of [palette.ink, palette.ink2, palette.ink3, palette.accent]) {
        expect(contrast(ink, surface), `${ink} on ${surface}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it("gives the map a graphite ground without a tint, and gray for all that is not data", () => {
    expect(scene.page).toBe("#0c0d0f");
    const grays = Object.entries(scene).filter(([name]) => !(name in MARK_COLORS));
    expect(grays.map(([name]) => name)).toContain("floor");
    for (const [name, value] of grays) {
      const channels = value.startsWith("#")
        ? [1, 3, 5].map((i) => Number.parseInt(value.slice(i, i + 2), 16))
        : (value.match(/\d+/g) ?? []).slice(0, 3).map(Number);
      expect(Math.max(...channels) - Math.min(...channels), name).toBeLessThanOrEqual(5);
    }
  });

  it("has one ground for the page and the map, so the map has no edge", () => {
    expect(palette.page).toBe(scene.page);
  });

  it("keeps the labels on the map readable", () => {
    for (const ink of [scene.ink, scene.ink2, scene.ink3]) {
      expect(contrast(ink, scene.page), ink).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("gives a value the color that the scale has there", () => {
    for (const { at, color } of aurora) expect(auroraColor(at)).toBe(color);
    // Between two stops, each part of the color is between theirs.
    const [from, to] = [channels("#3d72ff"), channels("#25c3f7")];
    channels(auroraColor(0.4)).forEach((value, i) => {
      const expected = (from[i] ?? 0) + ((to[i] ?? 0) - (from[i] ?? 0)) / 3;
      expect(Math.abs(value - expected)).toBeLessThanOrEqual(0.51);
    });
  });

  it("makes a higher value lighter, so its order reads without the hue", () => {
    const light = Array.from({ length: 21 }, (_, i) => luminance(auroraColor(i / 20)));
    for (let i = 1; i < light.length; i++) expect(light[i]).toBeGreaterThan(light[i - 1] ?? 1);
    expect(contrast(auroraColor(0), scene.page)).toBeGreaterThan(2.5);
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
