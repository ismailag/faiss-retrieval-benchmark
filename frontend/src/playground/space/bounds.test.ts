import { describe, expect, it } from "vitest";
import { computeBounds } from "./bounds";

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
