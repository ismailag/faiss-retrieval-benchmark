import { describe, expect, it } from "vitest";
import { dotsAt, levelColors } from "./cloud";

const WIDTH = 1_200;
const HEIGHT = 700;
const dots = (seconds: number, width = WIDTH, height = HEIGHT) => dotsAt(width, height, seconds);
const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const minute = Array.from({ length: 120 }, (_, i) => i / 2);

describe("the waves of the skeleton", () => {
  it("light the dots between nothing and full, and use most of that range", () => {
    const values = dots(3).map((dot) => dot.level);
    expect(Math.min(...values)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...values)).toBeLessThanOrEqual(1);
    expect(Math.min(...values)).toBeLessThan(0.05);
    expect(Math.max(...values)).toBeGreaterThan(0.8);
  });

  it("flow: no dot jumps from one frame to the next, and a second later the picture is another", () => {
    const [now, next, later] = [dots(10), dots(10 + 1 / 30), dots(11)];
    const steps = (other: typeof now) => now.map((dot, i) => Math.abs(dot.level - (other[i]?.level ?? 0)));
    expect(Math.max(...steps(next))).toBeLessThan(0.1);
    expect(mean(steps(later))).toBeGreaterThan(0.05);
  });

  it("never flash: the light of the whole cloud stays about the same", () => {
    const light = minute.map((seconds) => mean(dots(seconds).map((dot) => dot.level)));
    expect(Math.min(...light)).toBeGreaterThan(0.65 * mean(light));
    expect(Math.max(...light)).toBeLessThan(1.35 * mean(light));
  });
});

describe("the dots of the skeleton", () => {
  it("lie in the view and leave its corners empty", () => {
    for (const { x, y } of dots(5)) {
      expect(x).toBeGreaterThan(0);
      expect(x).toBeLessThan(WIDTH);
      expect(y).toBeGreaterThan(0);
      expect(y).toBeLessThan(HEIGHT);
      expect(Math.min(x, WIDTH - x) + Math.min(y, HEIGHT - y)).toBeGreaterThan(80);
    }
  });

  it("stay small and few in a very wide window", () => {
    const wide = dots(5, 2_840, 1_143);
    expect(wide.length).toBeLessThan(5_000);
    expect(Math.max(...wide.map((dot) => dot.radius))).toBeLessThan(2.5);
    expect(dots(0, 500, 400).length).toBeGreaterThan(150);
  });

  it("are larger where a wave is", () => {
    const sorted = dots(5).sort((a, b) => a.level - b.level);
    expect(sorted.at(-1)?.radius).toBeGreaterThan(1.8 * mean(sorted.slice(0, 100).map((dot) => dot.radius)));
  });

  it("go from gray to the colors of the map", () => {
    expect(levelColors[0]).toMatch(/^rgba\((\d+), \1, \1, /);
    expect(levelColors.at(-1)).toMatch(/^rgba\(/);
    expect(new Set(levelColors).size).toBe(levelColors.length);
  });
});
