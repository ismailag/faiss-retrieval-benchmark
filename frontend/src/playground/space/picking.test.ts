import { OrthographicCamera, PerspectiveCamera } from "three";
import { describe, expect, it } from "vitest";
import { dragTo, nearestIndex, niceStep, pick, project, rayPlane, ticks } from "./picking";

function perspective(position: [number, number, number]): PerspectiveCamera {
  const camera = new PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(...position);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  return camera;
}

function topDown(): OrthographicCamera {
  const camera = new OrthographicCamera(-2, 2, 2, -2, 0.1, 100);
  camera.position.set(0, 0, 10);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  return camera;
}

describe("project", () => {
  it("maps the look-at point to the viewport center and keeps screen axes upright", () => {
    const out = project([0, 0, 0, 1, 0, 0, 0, 1, 0], perspective([0, 0, 10]), 200, 100, new Float32Array(6));
    expect(out[0]).toBeCloseTo(100);
    expect(out[1]).toBeCloseTo(50);
    expect(out[2]).toBeGreaterThan(100); // +x is to the right
    expect(out[5]).toBeLessThan(50); // +y is up, so a smaller pixel row
  });

  it("returns NaN for a point behind the camera", () => {
    const out = project([0, 0, 20], perspective([0, 0, 10]), 200, 200, new Float32Array(2));
    expect(Number.isNaN(out[0])).toBe(true);
  });
});

describe("nearestIndex and pick", () => {
  const cloud = Float32Array.from([10, 10, 50, 50, 52, 50, Number.NaN, Number.NaN]);

  it("finds the nearest point within the radius and nothing beyond it", () => {
    expect(nearestIndex(cloud, 53, 50, 6)).toBe(2);
    expect(nearestIndex(cloud, 30, 30, 6)).toBe(-1);
  });

  it("prefers a mark within the radius over a nearer cloud point", () => {
    const marks = Float32Array.from([47, 50]);
    expect(pick(marks, cloud, 51, 50, 6)).toEqual({ kind: "mark", index: 0 });
    expect(pick(marks, cloud, 11, 11, 6)).toEqual({ kind: "point", index: 0 });
    expect(pick(marks, cloud, 200, 200, 6)).toBeNull();
  });
});

describe("dragTo", () => {
  it("keeps the point where it was when the pointer has not moved", () => {
    const camera = perspective([4, 3, 6]);
    expect(dragTo(camera, [1, 0.5, -0.2], [0.1, 0.2], [0.1, 0.2], false)).toEqual([1, 0.5, -0.2]);
  });

  it("moves the point in the plane that faces the camera", () => {
    const camera = perspective([0, 0, 10]);
    const [x, y, z] = dragTo(camera, [1, 1, 0], [0, 0], [0.2, 0], false);
    expect(x).toBeGreaterThan(1);
    expect(y).toBeCloseTo(1);
    expect(z).toBeCloseTo(0);
  });

  it("changes only y while the vertical constraint is on", () => {
    const camera = perspective([5, 5, 5]);
    const [x, y, z] = dragTo(camera, [1, 0, 1], [0, 0], [0.3, 0.4], true);
    expect(x).toBe(1);
    expect(z).toBe(1);
    expect(y).not.toBeCloseTo(0);
  });

  it("stays in its plane under a top-down 2-D camera", () => {
    const [x, y, z] = dragTo(topDown(), [0.5, 0.5, 0], [0, 0], [0.5, -0.5], false);
    expect(x).toBeCloseTo(1.5);
    expect(y).toBeCloseTo(-0.5);
    expect(z).toBe(0);
  });
});

describe("rayPlane", () => {
  it("finds the 2-D data point under the pointer", () => {
    const hit = rayPlane(topDown(), [0.5, -0.25], [0, 0, 0], [0, 0, 1]);
    expect(hit?.[0]).toBeCloseTo(1);
    expect(hit?.[1]).toBeCloseTo(-0.5);
    expect(hit?.[2]).toBeCloseTo(0);
  });
});

describe("niceStep", () => {
  it("rounds up to 1, 2 or 5 times a power of ten", () => {
    expect([0.7, 1, 1.2, 2.5, 4, 6, 0.013, 0.0049, 1234].map(niceStep)).toEqual([
      1, 1, 2, 5, 5, 10, 0.02, 0.005, 2000,
    ]);
  });
});

describe("ticks", () => {
  const cases: [number, number][] = [
    [0, 1],
    [-0.37, 1.23],
    [-3, 3.5],
    [0.12345, 0.12349],
    [120, 9800],
  ];

  it.each(cases)("uses 1, 2 or 5 steps with distinct labels inside [%d, %d]", (min, max) => {
    const { values, step, decimals } = ticks(min, max, 6);
    const mantissa = step / 10 ** Math.floor(Math.log10(step));
    expect([1, 2, 5]).toContainEqual(Math.round(mantissa));
    expect(values.length).toBeGreaterThanOrEqual(3);
    expect(values.length).toBeLessThanOrEqual(13);
    for (const v of values) {
      expect(v).toBeGreaterThanOrEqual(min - step * 1e-9);
      expect(v).toBeLessThanOrEqual(max + step * 1e-9);
    }
    const labels = values.map((v) => v.toFixed(decimals));
    expect(new Set(labels).size).toBe(labels.length);
  });
});
