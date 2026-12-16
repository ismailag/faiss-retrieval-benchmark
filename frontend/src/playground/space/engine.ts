import {
  BufferAttribute,
  MOUSE,
  MathUtils,
  OrthographicCamera,
  PerspectiveCamera,
  Quaternion,
  Scene,
  Spherical,
  TOUCH,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { PointsResponse, SearchResponse } from "../../api";
import { palette } from "../../theme";
import {
  type Encoding,
  type Mode,
  type Toggle,
  type Vec3,
  describeCell,
  describePoint,
  encode,
  isStale,
  vec3,
} from "./encoding";
import {
  Cloud,
  GridLayer,
  LineLayer,
  type MarkItem,
  MarkLayer,
  QueryLayer,
  SphereLayer,
  type ViewScale,
} from "./layers";
import { Fader, Tween, easeInOut } from "./motion";
import { dragTo, niceStep, pick, project, rayPlane, ticks } from "./picking";

/**
 * The vector space: one WebGL renderer and one canvas behind two views (exact, approximate),
 * each drawn in its own scissor rectangle, sharing one set of point positions on the GPU.
 * Synced views share one camera rig; unsynced, the approximate view gets its own. 3-D uses a
 * perspective camera that orbits; 2-D a top-down orthographic camera that pans. React owns the
 * DOM around it; this class owns the scene, the input and the frame loop, and reports a new
 * query through `onQuery`.
 */

const DRAG_TOLERANCE_PX = 4;
const PICK_RADIUS_PX = 9;
const QUERY_GRAB_PX = 14;
const STALE_ALPHA = 0.38;
const MARK_SIZE = 20;
const CELL_SIZE = 20;
const FOV = 40;
const HOME_DIRECTION = new Vector3(0.62, 0.42, 1).normalize();
const HOME_DISTANCE = 2.2;
const ZOOM_TIME = 0.09;
/** 2-D zoom range, relative to the whole dataset in view. */
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 400;
/** Tick labels stay out of this corner, where the axis indicator sits. */
const CORNER_PX = 72;
/** Transition lengths, in milliseconds. */
const FADE_MS = 260;
const RADIUS_MS = 300;
const STALE_MS = 160;
const HOVER_MS = 150;
const GLIDE_MS = 380;
/** The query's halo breathes once in this many milliseconds, drawn at about 30 frames a second. */
const BREATH_MS = 2800;
const BREATH_FRAME_MS = 33;

type Camera = PerspectiveCamera | OrthographicCamera;

interface Bounds {
  /** Mean of the points: the orbit center in 3-D. */
  center: Vec3;
  /** Middle of the bounding box: the framing center in 2-D. */
  middle: Vec3;
  radius: number;
  min: Vec3;
  max: Vec3;
}

export interface ViewElements {
  /** The view's area: takes pointer and keyboard input; the canvas draws behind it. */
  root: HTMLElement;
  tip: HTMLElement;
  axes: SVGSVGElement;
  /** 2-D axis labels are placed in here. */
  ticks: HTMLElement;
}

export interface EngineOptions {
  dim: 2 | 3;
  onQuery: (query: number[]) => void;
  /** The GPU context was lost; the view cannot draw any more. */
  onLost: () => void;
}

/** A camera, the point it looks at, and the camera's zoom and glide in progress. */
interface Rig {
  camera: Camera;
  target: Vector3;
  /** Perspective: the camera distance to reach. Orthographic: the zoom to reach. */
  zoomGoal: number | null;
  /** Orthographic: the pointer (normalized device coordinates) that stays put while zooming. */
  zoomAnchor: [number, number];
  /** Target x, y, z, distance, polar angle, azimuth, zoom; `then` runs when it ends. */
  glide: { tween: Tween; then?: () => void } | null;
}

interface MarkEntry extends MarkItem {
  key: string;
}

interface LinkEntry {
  key: string;
  from: Vec3;
  to: Vec3;
  color: string;
}

interface View {
  mode: Mode;
  els: ViewElements;
  rig: Rig;
  scene: Scene;
  controls: OrbitControls;
  cloud: Cloud | null;
  marks: MarkLayer;
  hover: MarkLayer;
  links: LineLayer;
  sphereLayer: SphereLayer;
  halo: QueryLayer;
  query: QueryLayer;
  drop: LineLayer;
  grid: GridLayer;
  encoding: Encoding | null;
  markFader: Fader<MarkEntry>;
  linkFader: Fader<LinkEntry>;
  radius: Tween;
  sphereAlpha: Tween;
  /** The last search region drawn; kept while it fades out. */
  sphere: { center: Vec3; radius: number } | null;
  /** A transition of this view ran on the last frame: draw its end state once more. */
  animating: boolean;
  markPositions: Float32Array;
  rect: { x: number; y: number; width: number; height: number };
  cloudXY: Float32Array;
  markXY: Float32Array;
  projected: boolean;
}

interface Drag {
  view: View;
  start: Vec3;
  from: [number, number];
  vertical: boolean;
}

function computeBounds(points: number[][]): Bounds {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  const sum: [number, number, number] = [0, 0, 0];
  for (const p of points) {
    const v = vec3(p);
    for (let i = 0; i < 3; i++) {
      min[i] = Math.min(min[i] ?? Infinity, v[i] ?? 0);
      max[i] = Math.max(max[i] ?? -Infinity, v[i] ?? 0);
      sum[i] = (sum[i] ?? 0) + (v[i] ?? 0);
    }
  }
  const n = Math.max(1, points.length);
  const center: Vec3 = [sum[0] / n, sum[1] / n, sum[2] / n];
  const middle: Vec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  let radius = 0;
  for (const p of points) {
    const v = vec3(p);
    radius = Math.max(radius, Math.hypot(v[0] - center[0], v[1] - center[1], v[2] - center[2]));
  }
  return { center, middle, radius: radius || 1, min, max };
}

/** Reuse or add `count` spans in `parent`, and hide the rest. */
function spans(parent: HTMLElement, className: string, count: number): HTMLElement[] {
  const all = [...parent.querySelectorAll<HTMLElement>(`span.${className}`)];
  while (all.length < count) {
    const span = document.createElement("span");
    span.className = className;
    parent.append(span);
    all.push(span);
  }
  all.forEach((span, i) => {
    span.hidden = i >= count;
  });
  return all.slice(0, count);
}

export class Engine {
  private readonly renderer: WebGLRenderer;
  private readonly flat: boolean;
  /** rigs[0] serves both views while synced; rigs[1] serves the approximate view otherwise. */
  private readonly rigs: [Rig, Rig];
  private readonly views: View[];
  private readonly cleanup: (() => void)[] = [];
  private synced = true;
  /** The view the reader last used: it leads when the cameras sync again. */
  private active: View | null = null;
  private bounds: Bounds | null = null;
  private points: PointsResponse | null = null;
  private positions: BufferAttribute | null = null;
  private result: SearchResponse | undefined;
  private pending = false;
  private requested: number[] = [];
  private hidden: ReadonlySet<Toggle> = new Set();
  private live: Vec3 | null = null;
  private drag: Drag | null = null;
  private pressed: { x: number; y: number } | null = null;
  private pointer: { view: View; x: number; y: number } | null = null;
  private hoverKey = "";
  private queryHover = 0;
  /** Orthographic: the world half-height shown at zoom 1. */
  private half = 1;
  private placed = false;
  /** The reader asked the system for reduced motion: every transition snaps. */
  private reduced = false;
  private readonly staleAlpha = new Tween([1], STALE_MS);
  private readonly hover = new Tween([0], HOVER_MS);
  private layersDirty = true;
  /** The stale dimming or the query hover changed on the last frame. */
  private shading = false;
  private lastBreath = 0;
  private visible = true;
  private dirty = true;
  private hoverDirty = false;
  private frame = 0;
  private lastTime = 0;
  private size = { width: 1, height: 1 };

  constructor(
    private readonly stage: HTMLElement,
    elements: Record<Mode, ViewElements>,
    private readonly options: EngineOptions,
  ) {
    this.flat = options.dim === 2;
    const rig = (): Rig => ({
      camera: this.flat ? new OrthographicCamera(-1, 1, 1, -1, 0.01, 100) : new PerspectiveCamera(FOV, 1, 0.01, 100),
      target: new Vector3(),
      zoomGoal: null,
      zoomAnchor: [0, 0],
      glide: null,
    });
    this.rigs = [rig(), rig()];
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.autoClear = false;
    const canvas = this.renderer.domElement;
    canvas.className = "space-canvas";
    stage.prepend(canvas);
    const lost = (event: Event) => {
      event.preventDefault();
      cancelAnimationFrame(this.frame);
      this.options.onLost();
    };
    canvas.addEventListener("webglcontextlost", lost);
    this.cleanup.push(() => canvas.removeEventListener("webglcontextlost", lost));

    this.views = (["exact", "approx"] as const).map((mode) => this.createView(mode, elements[mode]));

    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onMotion = () => {
      this.reduced = motion.matches;
      for (const view of this.views) view.controls.enableDamping = !this.reduced;
      this.dirty = true;
    };
    onMotion();
    motion.addEventListener("change", onMotion);
    this.cleanup.push(() => motion.removeEventListener("change", onMotion));

    const resize = new ResizeObserver(() => this.measure());
    resize.observe(stage);
    for (const view of this.views) resize.observe(view.els.root);
    const intersection = new IntersectionObserver(([entry]) => {
      this.visible = entry?.isIntersecting ?? true;
      this.dirty = true;
    });
    intersection.observe(stage);
    this.cleanup.push(() => {
      resize.disconnect();
      intersection.disconnect();
    });
    this.measure();
    this.frame = requestAnimationFrame(this.tick);
  }

  private listen<K extends keyof HTMLElementEventMap>(
    target: HTMLElement,
    type: K,
    handler: (event: HTMLElementEventMap[K]) => void,
    options?: AddEventListenerOptions,
  ): void {
    target.addEventListener(type, handler, options);
    this.cleanup.push(() => target.removeEventListener(type, handler, options));
  }

  private createView(mode: Mode, els: ViewElements): View {
    const scene = new Scene();
    const rig = this.rigs[0];
    const controls = new OrbitControls(rig.camera, els.root);
    controls.target = rig.target;
    controls.enableDamping = true;
    controls.dampingFactor = 0.085;
    controls.rotateSpeed = 0.75;
    controls.panSpeed = 0.9;
    controls.screenSpacePanning = true;
    if (this.flat) {
      controls.enableRotate = false;
      controls.mouseButtons = { LEFT: MOUSE.PAN, MIDDLE: MOUSE.DOLLY, RIGHT: MOUSE.PAN };
      controls.touches = { ONE: TOUCH.PAN, TWO: TOUCH.DOLLY_PAN };
      controls.minZoom = MIN_ZOOM;
      controls.maxZoom = MAX_ZOOM;
    }
    controls.addEventListener("change", () => {
      this.dirty = true;
    });
    const view: View = {
      mode,
      els,
      rig,
      scene,
      controls,
      cloud: null,
      marks: new MarkLayer(5),
      hover: new MarkLayer(7),
      links: new LineLayer(4),
      sphereLayer: new SphereLayer(this.flat),
      halo: new QueryLayer("halo"),
      query: new QueryLayer("core"),
      drop: new LineLayer(6),
      grid: new GridLayer(this.flat),
      encoding: null,
      markFader: new Fader<MarkEntry>(FADE_MS),
      linkFader: new Fader<LinkEntry>(FADE_MS),
      radius: new Tween([0], RADIUS_MS),
      sphereAlpha: new Tween([0], FADE_MS),
      sphere: null,
      animating: false,
      markPositions: new Float32Array(0),
      rect: { x: 0, y: 0, width: 1, height: 1 },
      cloudXY: new Float32Array(0),
      markXY: new Float32Array(0),
      projected: false,
    };
    scene.add(
      view.grid.object,
      ...view.sphereLayer.objects,
      view.halo.object,
      view.links.object,
      view.marks.object,
      view.drop.object,
      view.hover.object,
      view.query.object,
    );

    const root = els.root;
    this.listen(root, "pointerdown", (event) => this.onDown(view, event), { capture: true });
    this.listen(root, "pointermove", (event) => this.onMove(view, event));
    this.listen(root, "pointerup", (event) => this.onUp(view, event));
    this.listen(root, "pointercancel", () => this.endDrag(false));
    this.listen(root, "pointerleave", () => {
      if (this.pointer?.view === view) this.pointer = null;
      this.hoverDirty = true;
    });
    // Capture phase: runs before OrbitControls' own wheel handler and stops it, so the wheel
    // zooms smoothly here while a pinch still zooms through OrbitControls.
    this.listen(root, "wheel", (event) => this.onWheel(view, event), { capture: true, passive: false });
    this.listen(root, "keydown", (event) => this.onKey(view, event));
    return view;
  }

  /** Point a view, and its controls, at a rig. */
  private bind(view: View, rig: Rig): void {
    view.rig = rig;
    view.controls.object = rig.camera;
    view.controls.target = rig.target;
    view.controls.update();
    view.projected = false;
    this.dirty = true;
  }

  /** The distinct rigs in use: one while synced, two otherwise. */
  private get activeRigs(): Rig[] {
    return this.synced ? [this.rigs[0]] : [...this.rigs];
  }

  // --- data ---------------------------------------------------------------------------------

  setPoints(points: PointsResponse): void {
    if (points === this.points) return;
    this.points = points;
    const n = points.points.length;
    const array = new Float32Array(n * 3);
    points.points.forEach((p, i) => array.set(vec3(p), i * 3));
    this.positions = new BufferAttribute(array, 3);
    const bounds = computeBounds(points.points);
    this.bounds = bounds;
    const r = bounds.radius;
    for (const view of this.views) {
      if (view.cloud) {
        view.scene.remove(view.cloud.object);
        view.cloud.dispose();
      }
      view.cloud = new Cloud(this.positions, r * 0.0095);
      view.scene.add(view.cloud.object);
      view.cloudXY = new Float32Array(n * 2);
      view.projected = false;
      if (!this.flat) view.grid.set(bounds.center, this.floorLevel, r * 2.1, niceStep(r / 3), false);
      view.controls.minDistance = r * 0.06;
      view.controls.maxDistance = r * 8;
    }
    for (const { camera } of this.rigs) {
      camera.near = r * (this.flat ? 0.1 : 0.01);
      camera.far = r * (this.flat ? 20 : 40);
    }
    this.fitFrustum();
    if (!this.placed) {
      this.placed = true;
      this.reset();
    }
    this.applyResult();
  }

  setResult(
    result: SearchResponse | undefined,
    pending: boolean,
    query: number[],
    hidden: ReadonlySet<Toggle>,
  ): void {
    this.result = result;
    this.pending = pending;
    this.requested = query;
    this.hidden = hidden;
    this.applyResult();
  }

  /** The floor grid's height in 3-D: a little under the lowest point. */
  private get floorLevel(): number {
    const b = this.bounds;
    return b ? b.min[1] - b.radius * 0.08 : 0;
  }

  private get stale(): boolean {
    return isStale({
      result: this.result,
      pending: this.pending,
      dragging: this.drag !== null,
      query: this.requested,
    });
  }

  private applyResult(): void {
    const points = this.points;
    const now = performance.now();
    // During a drag the result cannot change; anything that does (the stale dimming) snaps.
    const snap = this.reduced || this.drag !== null;
    this.staleAlpha.set([this.stale ? STALE_ALPHA : 1], now, this.reduced);
    for (const view of this.views) {
      const encoding = points && this.result ? encode(view.mode, points, this.result, this.hidden) : null;
      view.encoding = encoding;
      view.cloud?.setScanned(encoding?.scanned ?? null);
      const marks: MarkEntry[] = (encoding?.marks ?? []).map((m) => ({
        key: m.key,
        position: m.position,
        color: m.color,
        shape: m.shape,
        // Unscanned cell centers stay in the background: there are many of them.
        alpha: m.category === "cell" ? 0.6 : 1,
        size: m.category.startsWith("cell") ? CELL_SIZE : MARK_SIZE,
      }));
      view.markFader.set(marks, now, snap);
      view.markPositions = Float32Array.from(marks.flatMap((m) => [...m.position]));
      view.markXY = new Float32Array(marks.length * 2);
      const colorOf = new Map(encoding?.marks.map((m) => [m.id, m.color]) ?? []);
      view.linkFader.set(
        (encoding?.links ?? []).map((link) => ({
          key: link.key,
          from: link.from,
          to: link.to,
          color: colorOf.get(link.id) ?? palette.correct,
        })),
        now,
        snap,
      );
      // The center never moves through space; only the radius eases between two results.
      const sphere = encoding?.sphere ?? null;
      if (sphere) {
        view.radius.set([sphere.radius], now, snap || view.sphere === null);
        view.sphere = sphere;
      }
      view.sphereAlpha.set([sphere ? 1 : 0], now, snap);
      view.projected = false;
    }
    this.layersDirty = true;
    this.hoverDirty = true;
    this.dirty = true;
  }

  /**
   * Advance the transitions and rewrite the layers they change; true while any runs. The frame
   * after a transition ends is written too: a long frame (a shader compiling) can skip the
   * transition's last steps, and its end state must still be drawn.
   */
  private animate(now: number): boolean {
    const stale = this.staleAlpha.value(now)[0] ?? 1;
    const shading = this.staleAlpha.busy(now) || this.hover.busy(now);
    const reshade = shading || this.shading;
    this.shading = shading;
    let busy = shading;
    for (const view of this.views) {
      const moving =
        view.markFader.busy(now) ||
        view.linkFader.busy(now) ||
        view.radius.busy(now) ||
        view.sphereAlpha.busy(now);
      const ending = view.animating;
      view.animating = moving;
      if (!moving && !ending && !reshade && !this.layersDirty) continue;
      view.marks.set(
        view.markFader.frame(now).map(({ item, alpha }) => ({ ...item, alpha: item.alpha * alpha * stale })),
      );
      view.links.set(
        view.linkFader.frame(now).map(({ item, alpha, progress }) => ({
          from: item.from,
          // A new line grows out of the query towards its neighbor.
          to: [
            item.from[0] + (item.to[0] - item.from[0]) * progress,
            item.from[1] + (item.to[1] - item.from[1]) * progress,
            item.from[2] + (item.to[2] - item.from[2]) * progress,
          ],
          color: item.color,
          alpha: [0.18 * alpha * stale, 0.62 * alpha * stale],
        })),
      );
      const shownAlpha = view.sphereAlpha.value(now)[0] ?? 0;
      const sphere =
        view.sphere && shownAlpha > 0
          ? { center: view.sphere.center, radius: view.radius.value(now)[0] ?? 0 }
          : null;
      view.sphereLayer.set(sphere, shownAlpha * stale);
      busy ||= moving;
    }
    this.layersDirty = false;
    return busy;
  }

  /** The query as drawn: the dragged position, or the requested one. */
  private get queryPosition(): Vec3 | null {
    if (this.live) return this.live;
    return this.requested.length ? vec3(this.requested) : null;
  }

  // --- camera -------------------------------------------------------------------------------

  /** Fit every camera to the view's shape; 2-D also fits the data's bounding box at zoom 1. */
  private fitFrustum(): void {
    const rect = this.views[0]?.rect;
    const aspect = rect ? rect.width / rect.height : 1;
    const b = this.bounds;
    if (this.flat && b) {
      const halfX = (b.max[0] - b.min[0]) / 2;
      const halfY = (b.max[1] - b.min[1]) / 2;
      this.half = Math.max(halfY, halfX / aspect, 1e-6) * 1.1;
    }
    for (const { camera } of this.rigs) {
      if (camera instanceof OrthographicCamera) {
        camera.left = -this.half * aspect;
        camera.right = this.half * aspect;
        camera.top = this.half;
        camera.bottom = -this.half;
      } else {
        camera.aspect = aspect;
      }
      camera.updateProjectionMatrix();
    }
  }

  /** A rig as numbers a glide can ease: target x, y, z, distance, polar angle, azimuth, zoom. */
  private rigState(rig: Rig): number[] {
    const offset = new Spherical().setFromVector3(rig.camera.position.clone().sub(rig.target));
    const zoom = rig.camera instanceof OrthographicCamera ? rig.camera.zoom : 1;
    return [rig.target.x, rig.target.y, rig.target.z, offset.radius, offset.phi, offset.theta, zoom];
  }

  private applyRigState(rig: Rig, state: number[]): void {
    const [tx = 0, ty = 0, tz = 0, radius = 1, phi = 0, theta = 0, zoom = 1] = state;
    rig.target.set(tx, ty, tz);
    rig.camera.position.setFromSpherical(new Spherical(radius, phi, theta)).add(rig.target);
    if (rig.camera instanceof OrthographicCamera) {
      rig.camera.zoom = zoom;
      rig.camera.updateProjectionMatrix();
    }
    for (const view of this.views) if (view.rig === rig) view.controls.update();
    this.dirty = true;
  }

  /** Glide (or, with reduced motion, jump) a rig to a state; then run `then`. */
  private glide(rig: Rig, to: number[], then?: () => void): void {
    // Drop any orbit momentum first, so the glide does not fight it.
    for (const view of this.views) {
      if (view.rig !== rig) continue;
      view.controls.enableDamping = false;
      view.controls.update();
      view.controls.enableDamping = !this.reduced;
    }
    const from = this.rigState(rig);
    // Turn the short way round.
    const turn = (to[5] ?? 0) - (from[5] ?? 0);
    const target = [...to];
    target[5] = (from[5] ?? 0) + Math.atan2(Math.sin(turn), Math.cos(turn));
    rig.zoomGoal = null;
    const now = performance.now();
    const tween = new Tween(from, GLIDE_MS, easeInOut);
    tween.set(target, now, this.reduced);
    rig.glide = { tween, then };
    this.stepGlide(rig, now);
  }

  private stepGlide(rig: Rig, now: number): void {
    const glide = rig.glide;
    if (!glide) return;
    this.applyRigState(rig, glide.tween.value(now));
    if (glide.tween.busy(now)) return;
    rig.glide = null;
    glide.then?.();
  }

  /** End a rig's glide at once, at its destination; for input that interrupts it. */
  private finishGlide(rig: Rig): void {
    if (rig.glide) this.stepGlide(rig, Number.POSITIVE_INFINITY);
  }

  private state(target: Vector3, position: Vector3, zoom: number): number[] {
    const offset = new Spherical().setFromVector3(position.clone().sub(target));
    return [target.x, target.y, target.z, offset.radius, offset.phi, offset.theta, zoom];
  }

  /** Back to the starting view. */
  reset(): void {
    const b = this.bounds;
    if (!b) return;
    const to = this.flat
      ? this.state(new Vector3(b.middle[0], b.middle[1], 0), new Vector3(b.middle[0], b.middle[1], b.radius * 10), 1)
      : this.state(
          new Vector3(...b.center),
          new Vector3(...b.center).addScaledVector(HOME_DIRECTION, b.radius * HOME_DISTANCE),
          1,
        );
    for (const rig of this.activeRigs) this.glide(rig, to);
  }

  /** Center the view on the query and frame its search region. */
  focus(): void {
    const q = this.queryPosition;
    const b = this.bounds;
    if (!q || !b) return;
    const radius = this.stale ? 0 : (this.views[0]?.encoding?.sphere?.radius ?? 0);
    const target = new Vector3(...q);
    for (const rig of this.activeRigs) {
      if (rig.camera instanceof OrthographicCamera) {
        const wanted = Math.max(radius * 2.6, b.radius * 0.03);
        const zoom = MathUtils.clamp(this.half / wanted, MIN_ZOOM, MAX_ZOOM);
        this.glide(rig, this.state(target, target.clone().setZ(rig.camera.position.z), zoom));
      } else {
        const direction = rig.camera.position.clone().sub(rig.target).normalize();
        const distance = Math.max(radius * 3.4, b.radius * 0.15);
        this.glide(rig, this.state(target, target.clone().addScaledVector(direction, distance), 1));
      }
    }
  }

  /**
   * Sync both views to one camera, or give each its own. Turned on again, the other view's
   * camera glides to the camera of the view used last, and then both share it.
   */
  setSync(on: boolean): void {
    if (on === this.synced) return;
    const [shared, second] = this.rigs;
    const approx = this.views[1];
    if (!approx) return;
    if (!on) {
      this.synced = false;
      for (const rig of this.rigs) this.finishGlide(rig);
      this.applyRigState(second, this.rigState(shared));
      second.camera.projectionMatrix.copy(shared.camera.projectionMatrix);
      this.fitFrustum();
      this.bind(approx, second);
      return;
    }
    const leader = this.active?.rig ?? shared;
    const follower = leader === shared ? second : shared;
    const join = () => {
      this.synced = true;
      this.bind(approx, shared);
    };
    this.glide(follower, this.rigState(leader), join);
  }

  private onWheel(view: View, event: WheelEvent): void {
    event.preventDefault();
    event.stopImmediatePropagation();
    this.active = view;
    const rig = view.rig;
    this.finishGlide(rig);
    const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 100 : 1;
    const factor = Math.exp(event.deltaY * scale * 0.0012);
    if (rig.camera instanceof OrthographicCamera) {
      const [x, y] = this.local(view, event);
      rig.zoomAnchor = this.ndc(view, x, y);
      const goal = (rig.zoomGoal ?? rig.camera.zoom) / factor;
      rig.zoomGoal = MathUtils.clamp(goal, MIN_ZOOM, MAX_ZOOM);
    } else {
      const distance = rig.camera.position.distanceTo(rig.target);
      const goal = (rig.zoomGoal ?? distance) * factor;
      rig.zoomGoal = MathUtils.clamp(goal, view.controls.minDistance, view.controls.maxDistance);
    }
  }

  /** Move a rig a little towards its zoom goal. */
  private stepZoom(rig: Rig, dt: number): void {
    const goal = rig.zoomGoal;
    if (goal === null) return;
    const k = this.reduced ? 1 : 1 - Math.exp(-dt / ZOOM_TIME);
    const camera = rig.camera;
    if (camera instanceof OrthographicCamera) {
      const next = camera.zoom + (goal - camera.zoom) * k;
      const done = Math.abs(next - goal) < goal * 1e-3;
      // Keep the data point under the pointer where it is.
      const [ax, ay] = rig.zoomAnchor;
      const before = [ax * (camera.right / camera.zoom), ay * (camera.top / camera.zoom)];
      camera.zoom = done ? goal : next;
      camera.updateProjectionMatrix();
      const after = [ax * (camera.right / camera.zoom), ay * (camera.top / camera.zoom)];
      const shift = new Vector3((before[0] ?? 0) - (after[0] ?? 0), (before[1] ?? 0) - (after[1] ?? 0), 0);
      camera.position.add(shift);
      rig.target.add(shift);
      if (done) rig.zoomGoal = null;
    } else {
      const offset = camera.position.clone().sub(rig.target);
      const distance = offset.length();
      const next = distance + (goal - distance) * k;
      const done = Math.abs(next - goal) < goal * 1e-3;
      offset.setLength(done ? goal : next);
      camera.position.copy(rig.target).add(offset);
      if (done) rig.zoomGoal = null;
    }
    this.dirty = true;
  }

  // --- input --------------------------------------------------------------------------------

  private local(view: View, event: { clientX: number; clientY: number }): [number, number] {
    const box = view.els.root.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  private ndc(view: View, x: number, y: number): [number, number] {
    return [(x / view.rect.width) * 2 - 1, -(y / view.rect.height) * 2 + 1];
  }

  private queryDistance(view: View, x: number, y: number): number {
    const q = this.queryPosition;
    if (!q) return Infinity;
    const camera = view.rig.camera;
    camera.updateMatrixWorld();
    const [qx, qy] = project(q, camera, view.rect.width, view.rect.height, new Float32Array(2));
    return Math.hypot((qx ?? Number.NaN) - x, (qy ?? Number.NaN) - y) || Infinity;
  }

  private onDown(view: View, event: PointerEvent): void {
    const [x, y] = this.local(view, event);
    this.pressed = null;
    this.active = view;
    this.finishGlide(view.rig);
    if (event.button === 0 && this.queryDistance(view, x, y) <= QUERY_GRAB_PX) {
      const start = this.queryPosition;
      if (!start) return;
      // Our capture listener runs before OrbitControls' own; disabled, it ignores this press.
      for (const v of this.views) v.controls.enabled = false;
      view.els.root.setPointerCapture(event.pointerId);
      this.drag = { view, start, from: this.ndc(view, x, y), vertical: event.shiftKey };
      this.live = start;
      this.applyResult();
      event.preventDefault();
      return;
    }
    if (event.button === 0) this.pressed = { x: event.clientX, y: event.clientY };
  }

  private onMove(view: View, event: PointerEvent): void {
    const [x, y] = this.local(view, event);
    const drag = this.drag;
    if (drag && drag.view === view) {
      const ndc = this.ndc(view, x, y);
      if (event.shiftKey !== drag.vertical && this.live) {
        // Switching between free and vertical moves starts a new drag from here.
        this.drag = { view, start: this.live, from: ndc, vertical: event.shiftKey };
      }
      const d = this.drag ?? drag;
      const next = dragTo(view.rig.camera, d.start, d.from, ndc, d.vertical);
      this.live = this.flat ? [next[0], next[1], 0] : next;
      this.dirty = true;
      return;
    }
    // No hover while a button is down: the view is rotating or panning.
    this.pointer = event.buttons === 0 ? { view, x, y } : null;
    this.hoverDirty = true;
  }

  private onUp(view: View, event: PointerEvent): void {
    if (this.drag) {
      this.endDrag(true);
      return;
    }
    const pressed = this.pressed;
    this.pressed = null;
    if (!pressed || event.button !== 0) return;
    // A drag rotates or pans the view; only a click without movement searches.
    if (Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) > DRAG_TOLERANCE_PX) return;
    const [x, y] = this.local(view, event);
    if (this.flat) {
      // 2-D: search from the spot under the pointer, point or not.
      const hit = rayPlane(view.rig.camera, this.ndc(view, x, y), [0, 0, 0], [0, 0, 1]);
      if (hit) this.submit(hit);
      return;
    }
    this.ensureProjected(view);
    const hit = pick(new Float32Array(0), view.cloudXY, x, y, PICK_RADIUS_PX);
    const point = hit ? this.points?.points[hit.index] : undefined;
    if (point) this.submit(vec3(point));
  }

  private endDrag(commit: boolean): void {
    const drag = this.drag;
    if (!drag) return;
    this.drag = null;
    for (const v of this.views) v.controls.enabled = true;
    const live = this.live;
    this.live = null;
    if (commit && live) this.submit(live);
    else this.applyResult();
  }

  /** Ask for a search from `query`; draw the query there at once, before React answers. */
  private submit(query: Vec3): void {
    const q = this.flat ? [query[0], query[1]] : [...query];
    this.requested = q;
    this.applyResult();
    this.options.onQuery(q);
  }

  private onKey(view: View, event: KeyboardEvent): void {
    this.active = view;
    if (event.key === "r" || event.key === "R") {
      this.reset();
      return;
    }
    if (event.key === "f" || event.key === "F") {
      this.focus();
      return;
    }
    const arrows: Record<string, [number, number]> = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, 1],
      ArrowDown: [0, -1],
    };
    const move = arrows[event.key];
    const q = this.queryPosition;
    if (!move || !q || !this.bounds) return;
    event.preventDefault();
    // Nudge the query in the screen plane: right and up as this view's camera sees them.
    const camera = view.rig.camera;
    const step = this.bounds.radius * (event.shiftKey ? 0.1 : 0.02);
    const right = new Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const up = new Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
    const next = new Vector3(...q).addScaledVector(right, move[0] * step).addScaledVector(up, move[1] * step);
    this.submit([next.x, next.y, this.flat ? 0 : next.z]);
  }

  // --- frame --------------------------------------------------------------------------------

  private measure(): void {
    const box = this.stage.getBoundingClientRect();
    this.size = { width: Math.max(1, box.width), height: Math.max(1, box.height) };
    this.renderer.setSize(this.size.width, this.size.height, false);
    for (const view of this.views) {
      const r = view.els.root.getBoundingClientRect();
      view.rect = {
        x: r.left - box.left,
        y: r.top - box.top,
        width: Math.max(1, r.width),
        height: Math.max(1, r.height),
      };
      view.projected = false;
    }
    this.fitFrustum();
    this.dirty = true;
  }

  private ensureProjected(view: View): void {
    if (view.projected || !this.positions) return;
    const camera = view.rig.camera;
    camera.updateMatrixWorld();
    const { width, height } = view.rect;
    project(this.positions.array, camera, width, height, view.cloudXY);
    project(view.markPositions, camera, width, height, view.markXY);
    view.projected = true;
  }

  private tick = (time: number): void => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = this.lastTime ? Math.min(0.1, (time - this.lastTime) / 1000) : 1 / 60;
    this.lastTime = time;
    if (!this.visible) return;
    for (const view of this.views) {
      if (view.controls.update(dt)) this.dirty = true;
    }
    for (const rig of this.rigs) {
      this.stepZoom(rig, dt);
      this.stepGlide(rig, time);
    }
    if (this.animate(time)) this.dirty = true;
    // The breathing halo needs few frames: it is slow.
    if (!this.reduced && this.queryPosition && time - this.lastBreath >= BREATH_FRAME_MS) {
      this.lastBreath = time;
      this.dirty = true;
    }
    if (this.dirty) {
      for (const view of this.views) view.projected = false;
      this.hoverDirty = true;
    }
    if (this.hoverDirty) this.updateHover();
    if (this.dirty) {
      this.dirty = false;
      this.render();
    }
  };

  private updateHover(): void {
    this.hoverDirty = false;
    const p = this.pointer;
    let key = "";
    let lines: string[] | null = null;
    let at: Vec3 | null = null;
    let overQuery = false;
    if (p && !this.drag && this.points) {
      const view = p.view;
      overQuery = this.queryDistance(view, p.x, p.y) <= QUERY_GRAB_PX;
      if (overQuery) {
        const q = this.queryPosition;
        key = "query";
        lines = [
          `query (${(q ?? []).slice(0, this.flat ? 2 : 3).map((v) => v.toFixed(3)).join(", ")})`,
          this.flat ? "drag to move · Shift: only up and down" : "drag to move · Shift: up and down",
        ];
      } else {
        this.ensureProjected(view);
        const hit = pick(view.markXY, view.cloudXY, p.x, p.y, PICK_RADIUS_PX);
        const mark = hit?.kind === "mark" ? view.encoding?.marks[hit.index] : undefined;
        if (mark && this.result) {
          const cell = mark.category === "cell" || mark.category === "cellScanned";
          key = `${view.mode}:${mark.key}`;
          lines = cell
            ? describeCell(this.result, mark.id)
            : describePoint(view.mode, this.points, this.result, mark.id);
          at = mark.position;
        } else if (hit?.kind === "point") {
          key = `${view.mode}:point:${hit.index}`;
          lines = describePoint(view.mode, this.points, this.result, hit.index);
          at = vec3(this.points.points[hit.index]);
        }
      }
    }
    for (const view of this.views) {
      const tip = view.els.tip;
      const mine = p?.view === view && lines;
      tip.hidden = !mine;
      if (mine && p) {
        tip.textContent = lines?.join("\n") ?? "";
        const left = Math.min(p.x + 14, view.rect.width - tip.offsetWidth - 8);
        const top = Math.min(p.y + 14, view.rect.height - tip.offsetHeight - 8);
        tip.style.transform = `translate(${Math.max(8, left)}px, ${Math.max(8, top)}px)`;
      }
      const cursor = overQuery ? "move" : at ? "pointer" : this.flat ? "crosshair" : "";
      view.els.root.style.cursor = p?.view === view ? cursor : "";
    }
    if (key !== this.hoverKey || (overQuery ? 1 : 0) !== this.queryHover) {
      this.hoverKey = key;
      this.queryHover = overQuery ? 1 : 0;
      this.hover.set([this.queryHover], performance.now(), this.reduced);
      for (const view of this.views) {
        view.hover.set(at ? [{ position: at, color: palette.query, shape: "hover", alpha: 0.85, size: 22 }] : []);
      }
      this.dirty = true;
    }
  }

  /** The world rectangle an orthographic camera shows: [minX, maxX, minY, maxY]. */
  private visibleRect(camera: Camera): [number, number, number, number] {
    const c = camera as OrthographicCamera;
    const w = c.right / c.zoom;
    const h = c.top / c.zoom;
    return [c.position.x - w, c.position.x + w, c.position.y - h, c.position.y + h];
  }

  private scale(view: View): ViewScale {
    const pixelRatio = this.renderer.getPixelRatio();
    const camera = view.rig.camera;
    if (camera instanceof OrthographicCamera) {
      const [, , y0, y1] = this.visibleRect(camera);
      return { pxPerUnit: view.rect.height / (y1 - y0), pixelRatio, ortho: true, fade: [0, 1] };
    }
    const center = new Vector3(...(this.bounds?.center ?? [0, 0, 0]));
    const distance = camera.position.distanceTo(center);
    const r = this.bounds?.radius ?? 1;
    return {
      pxPerUnit: view.rect.height / (2 * Math.tan(MathUtils.degToRad(FOV / 2))),
      pixelRatio,
      ortho: false,
      fade: [distance - r * 0.6, distance + r * 1.1],
    };
  }

  private render(): void {
    const now = performance.now();
    const pulse = this.reduced ? 0 : 0.5 + 0.5 * Math.sin((now / BREATH_MS) * Math.PI * 2);
    const q = this.queryPosition;
    const level = this.floorLevel;
    const dropping = !this.flat && q !== null && (this.drag !== null || this.queryHover > 0);
    this.renderer.setScissorTest(false);
    this.renderer.clear();
    this.renderer.setScissorTest(true);
    for (const view of this.views) {
      const camera = view.rig.camera;
      camera.updateMatrixWorld();
      let step = 0;
      if (this.flat) {
        const [x0, x1, y0, y1] = this.visibleRect(camera);
        step = ticks(x0, x1, 6).step;
        view.grid.set([(x0 + x1) / 2, (y0 + y1) / 2, 0], 0, Math.hypot(x1 - x0, y1 - y0), step, true);
      }
      const scale = this.scale(view);
      view.cloud?.setScale(scale);
      view.marks.setScale(scale);
      view.hover.setScale(scale);
      const hover = this.hover.value(now)[0] ?? 0;
      for (const part of [view.halo, view.query]) {
        part.setScale(scale);
        part.set(q, hover, pulse);
      }
      view.drop.set(
        dropping && q
          ? [{ from: q, to: [q[0], level, q[2]], color: palette.query, alpha: [0.55, 0.08] }]
          : [],
      );
      const { x, y, width, height } = view.rect;
      const bottom = this.size.height - y - height;
      this.renderer.setViewport(x, bottom, width, height);
      this.renderer.setScissor(x, bottom, width, height);
      this.renderer.render(view.scene, camera);
      this.updateAxes(view);
      if (this.flat) this.updateTicks(view, step);
    }
  }

  /** The XYZ indicator: each data axis as the view's camera sees it, drawn from the corner. */
  private updateAxes(view: View): void {
    const inverse = new Quaternion().copy(view.rig.camera.quaternion).invert();
    const axes: [string, Vector3][] = [
      ["x", new Vector3(1, 0, 0)],
      ["y", new Vector3(0, 1, 0)],
      ["z", new Vector3(0, 0, 1)],
    ];
    for (const [name, axis] of axes) {
      const group = view.els.axes.querySelector(`[data-axis="${name}"]`);
      const line = group?.querySelector("line");
      const label = group?.querySelector("text");
      if (!group || !line || !label) continue;
      if (this.flat && name === "z") {
        group.setAttribute("visibility", "hidden");
        continue;
      }
      const v = axis.clone().applyQuaternion(inverse);
      const length = 21;
      line.setAttribute("x2", String(28 + v.x * length));
      line.setAttribute("y2", String(28 - v.y * length));
      label.setAttribute("x", String(28 + v.x * (length + 7)));
      label.setAttribute("y", String(28 - v.y * (length + 7) + 3.5));
      group.setAttribute("opacity", String(Math.min(1, 0.55 + 0.45 * Math.max(0, v.z + 0.4))));
    }
  }

  /**
   * 2-D axis labels along the bottom and left edges. Both axes share one scale, so the y labels
   * use the x step, which is also the grid's step.
   */
  private updateTicks(view: View, step: number): void {
    const [x0, x1, y0, y1] = this.visibleRect(view.rig.camera);
    const xs = ticks(x0, x1, 6);
    const ys: number[] = [];
    for (let i = Math.ceil(y0 / step - 1e-9); i <= Math.floor(y1 / step + 1e-9); i++) {
      ys.push(Number((i * step).toFixed(xs.decimals)));
    }
    const { width, height } = view.rect;
    const xPlaced = xs.values
      .map((v) => ({ v, px: ((v - x0) / (x1 - x0)) * width }))
      .filter(({ px }) => px > CORNER_PX && px < width - 24);
    spans(view.els.ticks, "tick-x", xPlaced.length).forEach((span, i) => {
      const t = xPlaced[i];
      if (!t) return;
      span.textContent = t.v.toFixed(xs.decimals);
      span.style.transform = `translate(${t.px}px, ${height - 22}px) translateX(-50%)`;
    });
    const yPlaced = ys
      .map((v) => ({ v, px: ((y1 - v) / (y1 - y0)) * height }))
      .filter(({ px }) => px > 64 && px < height - CORNER_PX);
    spans(view.els.ticks, "tick-y", yPlaced.length).forEach((span, i) => {
      const t = yPlaced[i];
      if (!t) return;
      span.textContent = t.v.toFixed(xs.decimals);
      span.style.transform = `translate(12px, ${t.px}px) translateY(-50%)`;
    });
  }

  dispose(): void {
    cancelAnimationFrame(this.frame);
    for (const remove of this.cleanup) remove();
    for (const view of this.views) {
      view.controls.dispose();
      view.cloud?.dispose();
      view.marks.dispose();
      view.hover.dispose();
      view.links.dispose();
      view.sphereLayer.dispose();
      view.halo.dispose();
      view.query.dispose();
      view.drop.dispose();
      view.grid.dispose();
    }
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
