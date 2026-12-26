import { describe, expect, it } from "vitest";
import { computeBounds, homeDistance } from "./bounds";

describe("computeBounds", () => {
  it("centers on the mean and frames the bounding box of 3-D points", () => {
    const b = computeBounds([
      [0, 0, 0],
      [4, 0, 0],
      [0, 2, 0],
      [0, 0, 6],
    ]);

    expect(b.center).toEqual([1, 0.5, 1.5]);
    expect(b.middle).toEqual([2, 1, 3]);
    expect(b.min).toEqual([0, 0, 0]);
    expect(b.max).toEqual([4, 2, 6]);
    expect(b.radius).toBeCloseTo(Math.hypot(1, 0.5, 4.5));
  });

  it("puts 2-D points on the z = 0 plane", () => {
    const b = computeBounds([
      [-1, -1],
      [3, 1],
    ]);

    expect(b.center).toEqual([1, 0, 0]);
    expect(b.min).toEqual([-1, -1, 0]);
    expect(b.max).toEqual([3, 1, 0]);
    expect(b.radius).toBeCloseTo(Math.hypot(2, 1));
  });

  it("uses radius 1 when every point sits on the center", () => {
    expect(computeBounds([[2, 2, 2]]).radius).toBe(1);
  });
});

describe("homeDistance", () => {
  /** Half of the width that a camera with a 40 degree view sees at a distance, in radii. */
  const halfWidth = (distance: number, aspect: number) => Math.tan((20 * Math.PI) / 180) * distance * aspect;

  it("is the usual distance in a view as wide as the map was made for, and in a wider one", () => {
    expect(homeDistance(2.2, 1 / 0.74)).toBe(2.2);
    expect(homeDistance(2.2, 3)).toBe(2.2);
  });

  it("grows in a narrower view, so that the same width of the points stays in sight", () => {
    const usual = halfWidth(2.2, 1 / 0.74);
    for (const aspect of [1.2, 0.9, 0.6]) {
      expect(halfWidth(homeDistance(2.2, aspect), aspect), String(aspect)).toBeCloseTo(usual);
    }
  });
});
