import {
  AdditiveBlending,
  type Blending,
  BufferAttribute,
  BufferGeometry,
  CircleGeometry,
  DoubleSide,
  FrontSide,
  Group,
  LineSegments,
  Mesh,
  NormalBlending,
  PlaneGeometry,
  Points,
  ShaderMaterial,
  SphereGeometry,
} from "three";
import { aurora, palette } from "../../theme";
import type { Shape, Vec3 } from "./encoding";
import type { Blend } from "./motion";
import * as glsl from "./shaders";

/**
 * The three.js objects of one view, each one draw call. Only the Aurora points write depth, so
 * transparent layers never sort against each other; the draw order is fixed by `renderOrder`.
 */

type Rgb = [number, number, number];

/** sRGB components of a #rrggbb color, passed to the shaders unchanged. */
export function rgb(hex: string): Rgb {
  const n = Number.parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** Every shape a mark can have: a result's shapes, the hover ring and a hollow diamond. */
export type MarkShape = Shape | "hover" | "diamondOutline";

const SHAPE: Record<MarkShape, number> = {
  disc: 0,
  ring: 1,
  diamond: 2,
  square: 3,
  squareOutline: 4,
  hover: 5,
  diamondOutline: 6,
};

function material(
  vertexShader: string,
  fragmentShader: string,
  uniforms: Record<string, { value: unknown }>,
  blending: Blending = NormalBlending,
): ShaderMaterial {
  return new ShaderMaterial({
    vertexShader,
    fragmentShader,
    uniforms,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending,
  });
}

/** Per-view values the point and mark shaders need each frame. */
export interface ViewScale {
  /** CSS pixels per world unit, at distance 1 (perspective) or anywhere (orthographic). */
  pxPerUnit: number;
  pixelRatio: number;
  ortho: boolean;
  /** View distances where depth fading starts and ends. */
  fade: [number, number];
}

const cloudUniforms = (worldSize: number) => ({
  uWorldSize: { value: worldSize },
  uPxPerUnit: { value: 1 },
  uPixelRatio: { value: 1 },
  uOrtho: { value: 0 },
  uSizeRange: { value: [1.6, 5.5] },
  uFade: { value: [0, 1] },
  uIvf: { value: 0 },
  uAlpha: { value: 0.62 },
  uDim: { value: 0.42 },
  uColor: { value: rgb(palette.vector) },
  uScannedColor: { value: rgb(palette.vectorScanned) },
});

export class Cloud {
  readonly object: Points;
  private readonly material: ShaderMaterial;
  /** The material's uniforms: the shader reads these objects, so setting a value updates it. */
  private readonly uniforms: ReturnType<typeof cloudUniforms>;
  private readonly scanned: BufferAttribute;

  constructor(positions: BufferAttribute, worldSize: number) {
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", positions);
    this.scanned = new BufferAttribute(new Float32Array(positions.count), 1);
    geometry.setAttribute("aScanned", this.scanned);
    this.uniforms = cloudUniforms(worldSize);
    this.material = material(glsl.cloudVertex, glsl.cloudFragment, this.uniforms, AdditiveBlending);
    this.object = new Points(geometry, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 1;
  }

  /** Which points lie in a scanned IVF cell; null outside the approximate IVF view. */
  setScanned(scanned: Uint8Array | null): void {
    this.uniforms.uIvf.value = scanned ? 1 : 0;
    if (!scanned) return;
    const array = this.scanned.array as Float32Array;
    for (let i = 0; i < array.length; i++) array[i] = scanned[i] ?? 0;
    this.scanned.needsUpdate = true;
  }

  setScale(scale: ViewScale): void {
    const u = this.uniforms;
    u.uPxPerUnit.value = scale.pxPerUnit;
    u.uPixelRatio.value = scale.pixelRatio;
    u.uOrtho.value = scale.ortho ? 1 : 0;
    u.uFade.value = scale.fade;
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}

const auroraUniforms = (worldSize: number) => ({
  // three.js uploads a vec3 array only from one flat list of numbers.
  uStops: { value: aurora.flatMap((stop) => rgb(stop.color)) },
  uStopAt: { value: aurora.map((stop) => stop.at) },
  uNeutral: { value: rgb(palette.ink3) },
  uMix: { value: 1 },
  uWorldSize: { value: worldSize },
  uPxPerUnit: { value: 1 },
  uPixelRatio: { value: 1 },
  uOrtho: { value: 0 },
  uSizeRange: { value: [2.4, 8] },
  uFade: { value: [0, 1] },
});

/**
 * Points colored by a score. The points cover each other instead of adding their light, so a
 * point keeps its own color in a dense region; nearer points cover farther ones. Only the faint
 * glow around them adds up.
 */
export class AuroraCloud {
  readonly object = new Group();
  private readonly geometry = new BufferGeometry();
  private readonly materials: ShaderMaterial[] = [];
  private readonly uniforms: ReturnType<typeof auroraUniforms>;
  private readonly scores: BufferAttribute[];

  constructor(
    positions: BufferAttribute,
    worldSize: number,
    private readonly blend: Blend,
  ) {
    this.uniforms = auroraUniforms(worldSize);
    this.scores = [new BufferAttribute(blend.from, 1), new BufferAttribute(blend.to, 1)];
    this.geometry.setAttribute("position", positions);
    this.geometry.setAttribute("aFrom", this.scores[0] as BufferAttribute);
    this.geometry.setAttribute("aTo", this.scores[1] as BufferAttribute);
    for (const glow of [true, false]) {
      const layer = material(
        glsl.auroraVertex,
        glsl.auroraFragment,
        // The uniform objects are shared, so setting a value updates both layers.
        { ...this.uniforms, uGlow: { value: glow ? 1 : 0 } },
        glow ? AdditiveBlending : NormalBlending,
      );
      layer.defines = { STOPS: aurora.length };
      layer.depthTest = layer.depthWrite = !glow;
      const points = new Points(this.geometry, layer);
      points.frustumCulled = false;
      points.renderOrder = glow ? 1 : 2;
      this.materials.push(layer);
      this.object.add(points);
    }
  }

  /** The blend has new scores. */
  update(): void {
    for (const attribute of this.scores) attribute.needsUpdate = true;
  }

  setTime(now: number): void {
    this.uniforms.uMix.value = this.blend.progress(now);
  }

  setScale(scale: ViewScale): void {
    const u = this.uniforms;
    u.uPxPerUnit.value = scale.pxPerUnit;
    u.uPixelRatio.value = scale.pixelRatio;
    u.uOrtho.value = scale.ortho ? 1 : 0;
    u.uFade.value = scale.fade;
  }

  dispose(): void {
    this.geometry.dispose();
    for (const layer of this.materials) layer.dispose();
  }
}

export interface MarkItem {
  position: Vec3;
  color: string;
  shape: MarkShape;
  alpha: number;
  /** Sprite size in CSS pixels. */
  size: number;
}

/** Any number of marks as one point sprite batch; buffers grow and are rewritten in place. */
export class MarkLayer {
  readonly object: Points;
  private readonly material: ShaderMaterial;
  private readonly uniforms = { uPixelRatio: { value: 1 }, uOutline: { value: rgb(palette.page) } };
  private capacity = 0;

  constructor(renderOrder: number) {
    this.material = material(glsl.markVertex, glsl.markFragment, this.uniforms);
    this.object = new Points(new BufferGeometry(), this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = renderOrder;
    this.grow(16);
  }

  private grow(capacity: number): void {
    const geometry = this.object.geometry;
    geometry.dispose();
    const next = new BufferGeometry();
    next.setAttribute("position", new BufferAttribute(new Float32Array(capacity * 3), 3));
    next.setAttribute("aColor", new BufferAttribute(new Float32Array(capacity * 3), 3));
    next.setAttribute("aShape", new BufferAttribute(new Float32Array(capacity), 1));
    next.setAttribute("aAlpha", new BufferAttribute(new Float32Array(capacity), 1));
    next.setAttribute("aSize", new BufferAttribute(new Float32Array(capacity), 1));
    this.object.geometry = next;
    this.capacity = capacity;
  }

  set(items: readonly MarkItem[]): void {
    if (items.length > this.capacity) this.grow(Math.max(items.length, this.capacity * 2));
    const g = this.object.geometry;
    const attribute = (name: string) => g.getAttribute(name) as BufferAttribute;
    const position = attribute("position");
    const color = attribute("aColor");
    const shape = attribute("aShape");
    const alpha = attribute("aAlpha");
    const size = attribute("aSize");
    items.forEach((item, i) => {
      position.setXYZ(i, ...item.position);
      color.setXYZ(i, ...rgb(item.color));
      shape.setX(i, SHAPE[item.shape]);
      alpha.setX(i, item.alpha);
      size.setX(i, item.size);
    });
    for (const a of [position, color, shape, alpha, size]) a.needsUpdate = true;
    g.setDrawRange(0, items.length);
  }

  setScale(scale: ViewScale): void {
    this.uniforms.uPixelRatio.value = scale.pixelRatio;
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}

export interface LineItem {
  from: Vec3;
  to: Vec3;
  color: string;
  /** Alpha at `from` and at `to`. */
  alpha: [number, number];
}

/** Straight lines, one segment each, with a color and an alpha gradient per segment. */
export class LineLayer {
  readonly object: LineSegments;
  private readonly material: ShaderMaterial;
  private readonly uniforms = { uOpacity: { value: 1 } };
  private capacity = 0;

  constructor(renderOrder: number) {
    this.material = material(glsl.lineVertex, glsl.lineFragment, this.uniforms);
    this.object = new LineSegments(new BufferGeometry(), this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = renderOrder;
    this.grow(16);
  }

  private grow(capacity: number): void {
    this.object.geometry.dispose();
    const next = new BufferGeometry();
    next.setAttribute("position", new BufferAttribute(new Float32Array(capacity * 6), 3));
    next.setAttribute("aColor", new BufferAttribute(new Float32Array(capacity * 6), 3));
    next.setAttribute("aAlpha", new BufferAttribute(new Float32Array(capacity * 2), 1));
    this.object.geometry = next;
    this.capacity = capacity;
  }

  set(items: readonly LineItem[]): void {
    if (items.length > this.capacity) this.grow(Math.max(items.length, this.capacity * 2));
    const g = this.object.geometry;
    const position = g.getAttribute("position") as BufferAttribute;
    const color = g.getAttribute("aColor") as BufferAttribute;
    const alpha = g.getAttribute("aAlpha") as BufferAttribute;
    items.forEach((item, i) => {
      const c = rgb(item.color);
      position.setXYZ(i * 2, ...item.from);
      position.setXYZ(i * 2 + 1, ...item.to);
      color.setXYZ(i * 2, ...c);
      color.setXYZ(i * 2 + 1, ...c);
      alpha.setX(i * 2, item.alpha[0]);
      alpha.setX(i * 2 + 1, item.alpha[1]);
    });
    position.needsUpdate = color.needsUpdate = alpha.needsUpdate = true;
    g.setDrawRange(0, items.length * 2);
  }

  /** Multiplies every line's alpha. */
  setOpacity(opacity: number): void {
    this.uniforms.uOpacity.value = opacity;
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * The search region around the searched query. 3-D: a glass sphere with a faint equator for
 * depth. 2-D (`flat`): a faint disc with a crisp edge at the radius.
 */
export class SphereLayer {
  readonly shell: Mesh;
  private readonly equator: LineLayer;
  private readonly material: ShaderMaterial;
  private readonly uniforms = { uColor: { value: rgb(palette.sphere) }, uAlpha: { value: 1 } };

  constructor(flat: boolean) {
    this.material = flat
      ? material(glsl.discVertex, glsl.discFragment, this.uniforms)
      : material(glsl.sphereVertex, glsl.sphereFragment, this.uniforms);
    this.material.side = FrontSide;
    this.shell = new Mesh(flat ? new CircleGeometry(1, 160) : new SphereGeometry(1, 96, 64), this.material);
    this.shell.renderOrder = 2;
    this.shell.frustumCulled = false;
    this.equator = new LineLayer(3);
    const segments = 160;
    const edge = flat ? 0.75 : 0.3;
    this.equator.set(
      Array.from({ length: segments }, (_, i) => {
        const a = (i / segments) * Math.PI * 2;
        const b = ((i + 1) / segments) * Math.PI * 2;
        const at = (t: number): Vec3 => (flat ? [Math.cos(t), Math.sin(t), 0] : [Math.cos(t), 0, Math.sin(t)]);
        return { from: at(a), to: at(b), color: palette.sphere, alpha: [edge, edge] as [number, number] };
      }),
    );
  }

  get objects() {
    return [this.shell, this.equator.object];
  }

  set(sphere: { center: Vec3; radius: number } | null, alpha: number): void {
    const visible = sphere !== null && sphere.radius > 0;
    for (const object of this.objects) {
      object.visible = visible;
      if (!sphere || !visible) continue;
      object.position.set(...sphere.center);
      object.scale.setScalar(sphere.radius);
    }
    this.uniforms.uAlpha.value = alpha;
    this.equator.setOpacity(alpha);
  }

  dispose(): void {
    this.shell.geometry.dispose();
    this.material.dispose();
    this.equator.dispose();
  }
}

/** The query point: its halo (`part` "halo") or its core and ring ("core"), in one sprite. */
const queryUniforms = (part: "halo" | "core") => ({
  uSize: { value: 46 },
  uPixelRatio: { value: 1 },
  uColor: { value: rgb(palette.query) },
  uOutline: { value: rgb(palette.page) },
  uHover: { value: 0 },
  uPulse: { value: 0 },
  uPart: { value: part === "halo" ? 0 : 1 },
});

export class QueryLayer {
  readonly object: Points;
  private readonly material: ShaderMaterial;
  private readonly uniforms: ReturnType<typeof queryUniforms>;

  constructor(part: "halo" | "core") {
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new BufferAttribute(new Float32Array(3), 3));
    this.uniforms = queryUniforms(part);
    this.material = material(glsl.queryVertex, glsl.queryFragment, this.uniforms);
    this.object = new Points(geometry, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = part === "halo" ? 3 : 8;
  }

  set(position: Vec3 | null, hover: number, pulse: number): void {
    this.object.visible = position !== null;
    if (!position) return;
    const attribute = this.object.geometry.getAttribute("position") as BufferAttribute;
    attribute.setXYZ(0, ...position);
    attribute.needsUpdate = true;
    this.uniforms.uHover.value = hover;
    this.uniforms.uPulse.value = pulse;
  }

  setScale(scale: ViewScale): void {
    this.uniforms.uPixelRatio.value = scale.pixelRatio;
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}

/** A large plane with grid lines: under the data in 3-D (x-z), behind it in 2-D (x-y). */
const gridUniforms = (planeXY: boolean) => ({
  uColor: { value: rgb(palette.floor) },
  uStep: { value: 1 },
  uCenter: { value: [0, 0, 0] },
  uReach: { value: 1 },
  uAlpha: { value: planeXY ? 0.07 : 0.1 },
  uPlaneXY: { value: planeXY ? 1 : 0 },
});

export class GridLayer {
  readonly object: Mesh;
  private readonly material: ShaderMaterial;
  private readonly uniforms: ReturnType<typeof gridUniforms>;

  constructor(planeXY: boolean) {
    this.uniforms = gridUniforms(planeXY);
    this.material = material(glsl.gridVertex, glsl.gridFragment, this.uniforms);
    this.material.side = DoubleSide;
    this.object = new Mesh(new PlaneGeometry(1, 1), this.material);
    if (!planeXY) this.object.rotation.x = -Math.PI / 2;
    this.object.renderOrder = 0;
    this.object.frustumCulled = false;
  }

  /** Center the plane under (or behind) the data, `reach` wide, with lines every `step`. */
  set(center: Vec3, level: number, reach: number, step: number, planeXY: boolean): void {
    if (planeXY) this.object.position.set(center[0], center[1], level);
    else this.object.position.set(center[0], level, center[2]);
    this.object.scale.set(reach * 2, reach * 2, 1);
    const u = this.uniforms;
    u.uCenter.value = [...center];
    u.uReach.value = reach;
    u.uStep.value = step;
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}
