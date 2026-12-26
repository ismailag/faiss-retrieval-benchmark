import { type Vec3, vec3 } from "./encoding";

/** Where the points lie: what the cameras center on and how far they frame. */
export interface Bounds {
  /** Mean of the points: the orbit center in 3-D. */
  center: Vec3;
  /** Middle of the bounding box: the framing center in 2-D. */
  middle: Vec3;
  /** Largest distance from `center` to a point; 1 when every point sits on the center. */
  radius: number;
  min: Vec3;
  max: Vec3;
}

const AXES = [0, 1, 2] as const;

export function computeBounds(points: readonly (readonly number[])[]): Bounds {
  const vectors = points.map(vec3);
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  const sum: [number, number, number] = [0, 0, 0];
  for (const v of vectors) {
    for (const i of AXES) {
      min[i] = Math.min(min[i], v[i]);
      max[i] = Math.max(max[i], v[i]);
      sum[i] += v[i];
    }
  }
  const n = Math.max(1, vectors.length);
  const center: Vec3 = [sum[0] / n, sum[1] / n, sum[2] / n];
  const middle: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  let radius = 0;
  for (const v of vectors) {
    radius = Math.max(radius, Math.hypot(v[0] - center[0], v[1] - center[1], v[2] - center[2]));
  }
  return { center, middle, radius: radius || 1, min, max };
}

/** Width over height of the view that the 3-D start distances were chosen for. */
const USUAL_ASPECT = 1 / 0.74;

/**
 * How far a 3-D camera starts from the points, in radii. The camera's angle is fixed from top to
 * bottom, so a view that is narrower than usual would cut the points off at its sides: there, the
 * camera starts farther away.
 */
export function homeDistance(usual: number, aspect: number): number {
  return usual * Math.max(1, USUAL_ASPECT / aspect);
}
