import { type Camera, Matrix4, Plane, Raycaster, Vector2, Vector3 } from "three";
import type { Vec3 } from "./encoding";

/**
 * Screen-space picking and drag math for the vector space. Pure functions of a camera and
 * numbers, so they are tested with real three.js cameras and no WebGL.
 */

const clip = new Matrix4();

/**
 * Project world positions (x, y, z triples) to CSS pixels of a `width` x `height` viewport,
 * as (x, y) pairs in `out`. A point behind a perspective camera gets NaN. The camera's world
 * and projection matrices must be current.
 */
export function project(
  positions: ArrayLike<number>,
  camera: Camera,
  width: number,
  height: number,
  out: Float32Array,
): Float32Array {
  const m = clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
  const n = Math.min(positions.length / 3, out.length / 2);
  for (let i = 0; i < n; i++) {
    const x = positions[i * 3] ?? 0;
    const y = positions[i * 3 + 1] ?? 0;
    const z = positions[i * 3 + 2] ?? 0;
    const w = (m[3] ?? 0) * x + (m[7] ?? 0) * y + (m[11] ?? 0) * z + (m[15] ?? 0);
    if (w <= 1e-9) {
      out[i * 2] = Number.NaN;
      out[i * 2 + 1] = Number.NaN;
      continue;
    }
    const cx = ((m[0] ?? 0) * x + (m[4] ?? 0) * y + (m[8] ?? 0) * z + (m[12] ?? 0)) / w;
    const cy = ((m[1] ?? 0) * x + (m[5] ?? 0) * y + (m[9] ?? 0) * z + (m[13] ?? 0)) / w;
    out[i * 2] = ((cx + 1) / 2) * width;
    out[i * 2 + 1] = ((1 - cy) / 2) * height;
  }
  return out;
}

/** Index of the (x, y) pair nearest to the pointer within `radius` pixels, or -1. */
export function nearestIndex(xy: Float32Array, x: number, y: number, radius: number): number {
  let best = -1;
  let bestSquared = radius * radius;
  for (let i = 0; i < xy.length / 2; i++) {
    const dx = (xy[i * 2] ?? Number.NaN) - x;
    const dy = (xy[i * 2 + 1] ?? Number.NaN) - y;
    const squared = dx * dx + dy * dy;
    if (squared <= bestSquared) {
      best = i;
      bestSquared = squared;
    }
  }
  return best;
}

/** A mark under the pointer wins over a cloud point: marks are what the views are about. */
export function pick(
  marks: Float32Array,
  cloud: Float32Array,
  x: number,
  y: number,
  radius: number,
): { kind: "mark" | "point"; index: number } | null {
  const mark = nearestIndex(marks, x, y, radius);
  if (mark >= 0) return { kind: "mark", index: mark };
  const point = nearestIndex(cloud, x, y, radius);
  return point >= 0 ? { kind: "point", index: point } : null;
}

const raycaster = new Raycaster();
const plane = new Plane();

/** Where the ray under a pointer (normalized device coordinates) meets a plane, or null. */
export function rayPlane(
  camera: Camera,
  ndc: readonly [number, number],
  point: Vec3,
  normal: Vec3,
): Vec3 | null {
  raycaster.setFromCamera(new Vector2(ndc[0], ndc[1]), camera);
  plane.setFromNormalAndCoplanarPoint(new Vector3(...normal).normalize(), new Vector3(...point));
  const hit = raycaster.ray.intersectPlane(plane, new Vector3());
  return hit ? [hit.x, hit.y, hit.z] : null;
}

/**
 * Where a point dragged from pointer `from` to pointer `to` (normalized device coordinates)
 * goes. It moves in the plane through `start` that faces the camera, so it stays under the
 * pointer and never jumps. With `vertical`, only its y changes.
 */
export function dragTo(
  camera: Camera,
  start: Vec3,
  from: readonly [number, number],
  to: readonly [number, number],
  vertical: boolean,
): Vec3 {
  if (from[0] === to[0] && from[1] === to[1]) return start;
  const normal = camera.getWorldDirection(new Vector3());
  if (vertical) {
    normal.y = 0;
    if (normal.lengthSq() < 1e-12) return start;
  }
  const n: Vec3 = [normal.x, normal.y, normal.z];
  const a = rayPlane(camera, from, start, n);
  const b = rayPlane(camera, to, start, n);
  if (!a || !b) return start;
  if (vertical) return [start[0], start[1] + (b[1] - a[1]), start[2]];
  return [start[0] + (b[0] - a[0]), start[1] + (b[1] - a[1]), start[2] + (b[2] - a[2])];
}

/** The smallest of 1, 2, 5 or 10 times a power of ten that is at least `rough`. */
export function niceStep(rough: number): number {
  const exponent = Math.floor(Math.log10(rough));
  const scaled = (m: number) => (exponent >= 0 ? m * 10 ** exponent : m / 10 ** -exponent);
  const mantissa = [1, 2, 5, 10].find((m) => scaled(m) >= rough * (1 - 1e-12)) ?? 10;
  return scaled(mantissa);
}

/**
 * About `count` axis ticks inside [min, max] at a 1, 2 or 5 step, and the decimals that keep
 * every label distinct.
 */
export function ticks(min: number, max: number, count: number): { values: number[]; step: number; decimals: number } {
  const step = niceStep((max - min) / Math.max(1, count));
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const values: number[] = [];
  for (let i = first; i <= last; i++) values.push(Number((i * step).toFixed(decimals)));
  return { values, step, decimals };
}
