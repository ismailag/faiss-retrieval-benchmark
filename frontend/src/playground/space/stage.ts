import {
  BufferAttribute,
  MOUSE,
  MathUtils,
  type Object3D,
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
import { type Bounds, computeBounds, homeDistance } from "./bounds";
import { type SpacePoints, type Vec3, vec3 } from "./encoding";
import { GridLayer, type ViewScale } from "./layers";
import { Tween, easeInOut } from "./motion";
import { niceStep, project, ticks } from "./picking";

/**
 * What every vector-space engine shares: one WebGL renderer and one canvas behind one or more
 * views, each drawn in its own scissor rectangle; the cameras with their zoom, glides and
 * framing; the floor grid, the axis indicator and the tick labels; and the frame loop. 3-D uses a
 * perspective camera that orbits; 2-D a top-down orthographic camera that pans. A subclass
 * creates its views, calls `start` with them, and adds what its views draw and how they answer
 * the pointer.
 */

const FOV = 40;
const HOME_DIRECTION = new Vector3(0.62, 0.42, 1).normalize();
const HOME_DISTANCE = 2.2;
const ZOOM_TIME = 0.09;
/** 2-D zoom range, relative to the whole dataset in view. */
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 400;
/** Tick labels stay out of this corner, where the axis indicator sits. */
const CORNER_PX = 72;
const GLIDE_MS = 380;
const MS_PER_SECOND = 1000;

type Camera = PerspectiveCamera | OrthographicCamera;

export interface ViewElements {
  /** The view's area: takes pointer and keyboard input; the canvas draws behind it. */
  root: HTMLElement;
  tip: HTMLElement;
  axes: SVGSVGElement;
  /** 2-D axis labels are placed in here. */
  ticks: HTMLElement;
}

/** Where a camera stands: target x, y, z, distance, polar angle, azimuth, zoom. */
export type CameraState = readonly number[];

/** Where the camera stood when a view of `map` closed; the next view of that map starts there. */
export interface KeptCamera {
  map: string;
  camera: CameraState;
}

export interface StageOptions {
  dim: 2 | 3;
  /** Where the cameras start; the whole dataset in view when missing. */
  camera?: CameraState;
  /** 3-D: how far the starting camera stands in a view of the usual shape, in radii of the points;
   * 2.2 when missing. */
  homeDistance?: number;
  /** The GPU context was lost; the view cannot draw any more. */
  onLost: () => void;
}

/** A camera, the point it looks at, and the camera's zoom and glide in progress. */
export interface Rig {
  camera: Camera;
  target: Vector3;
  /** Perspective: the camera distance to reach. Orthographic: the zoom to reach. */
  zoomGoal: number | null;
  /** Orthographic: the pointer (normalized device coordinates) that stays put while zooming. */
  zoomAnchor: [number, number];
  /** Target x, y, z, distance, polar angle, azimuth, zoom; `then` runs when it ends. */
  glide: { tween: Tween; then?: () => void } | null;
}

/** One view: its DOM, its camera and what is drawn in it. */
export interface StageView {
  els: ViewElements;
  rig: Rig;
  scene: Scene;
  controls: OrbitControls;
  cloud: { object: Object3D; setScale: (scale: ViewScale) => void; dispose: () => void } | null;
  grid: GridLayer;
  rect: { x: number; y: number; width: number; height: number };
  cloudXY: Float32Array;
  projected: boolean;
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

export abstract class Stage<V extends StageView> {
  protected readonly renderer: WebGLRenderer;
  protected readonly flat: boolean;
  protected readonly cleanup: (() => void)[] = [];
  protected views: readonly V[] = [];
  /** The view the reader last used. */
  protected active: V | null = null;
  protected bounds: Bounds | null = null;
  protected points: SpacePoints | null = null;
  protected positions: BufferAttribute | null = null;
  protected pointer: { view: V; x: number; y: number } | null = null;
  /** Orthographic: the world half-height shown at zoom 1. */
  private half = 1;
  private placed = false;
  /** The reader asked the system for reduced motion: every transition snaps. */
  protected reduced = false;
  private visible = true;
  protected dirty = true;
  protected hoverDirty = false;
  private frame = 0;
  private lastTime = 0;
  private size = { width: 1, height: 1 };

  constructor(
    private readonly stage: HTMLElement,
    /** Every camera of the stage; a subclass decides which view uses which. */
    protected readonly rigs: readonly Rig[],
    private readonly stageOptions: StageOptions,
  ) {
    this.flat = stageOptions.dim === 2;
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
      this.stageOptions.onLost();
    };
    canvas.addEventListener("webglcontextlost", lost);
    this.cleanup.push(() => canvas.removeEventListener("webglcontextlost", lost));
  }

  /** Begin drawing `views`; a subclass calls it at the end of its constructor. */
  protected start(views: readonly V[]): void {
    this.views = views;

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
    resize.observe(this.stage);
    for (const view of this.views) resize.observe(view.els.root);
    const intersection = new IntersectionObserver(([entry]) => {
      this.visible = entry?.isIntersecting ?? true;
      this.dirty = true;
    });
    intersection.observe(this.stage);
    this.cleanup.push(() => {
      resize.disconnect();
      intersection.disconnect();
    });
    this.measure();
    this.frame = requestAnimationFrame(this.tick);
  }

  protected listen<K extends keyof HTMLElementEventMap>(
    target: HTMLElement,
    type: K,
    handler: (event: HTMLElementEventMap[K]) => void,
    options?: AddEventListenerOptions,
  ): void {
    target.addEventListener(type, handler, options);
    this.cleanup.push(() => target.removeEventListener(type, handler, options));
  }

  /** The parts of a view every engine has, with its camera controls. */
  protected createStageView(els: ViewElements, rig: Rig): Omit<StageView, "cloud"> {
    const scene = new Scene();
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
    const grid = new GridLayer(this.flat);
    scene.add(grid.object);
    return {
      els,
      rig,
      scene,
      controls,
      grid,
      rect: { x: 0, y: 0, width: 1, height: 1 },
      cloudXY: new Float32Array(0),
      projected: false,
    };
  }

  /** Zoom with the wheel, and forget the pointer when it leaves. */
  protected listenToView(view: V): void {
    const root = view.els.root;
    this.listen(root, "pointerleave", () => {
      if (this.pointer?.view === view) this.pointer = null;
      this.hoverDirty = true;
    });
    // Capture phase: runs before OrbitControls' own wheel handler and stops it, so the wheel
    // zooms smoothly here while a pinch still zooms through OrbitControls.
    this.listen(root, "wheel", (event) => this.onWheel(view, event), { capture: true, passive: false });
  }

  // --- what a subclass draws ------------------------------------------------------------------

  /** The points of one view, in its scene; `worldSize` is a point's diameter. */
  protected abstract createCloud(positions: BufferAttribute, worldSize: number): NonNullable<V["cloud"]>;
  /** Advance the transitions; true while the next frame must be drawn. */
  protected abstract animate(now: number): boolean;
  /** Update a view's own layers, just before it is drawn. */
  protected abstract prepare(view: V, scale: ViewScale, now: number): void;
  protected abstract updateHover(): void;

  // --- data ---------------------------------------------------------------------------------

  /** Draw other points; false if they are the ones already drawn. */
  protected replacePoints(points: SpacePoints): boolean {
    if (points === this.points) return false;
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
      const cloud = this.createCloud(this.positions, r * 0.0095);
      view.cloud = cloud;
      view.scene.add(cloud.object);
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
      if (this.stageOptions.camera) for (const rig of this.rigs) this.applyRigState(rig, this.stageOptions.camera);
      else this.reset();
    }
    return true;
  }

  /** The floor grid's height in 3-D: a little under the lowest point. */
  protected get floorLevel(): number {
    const b = this.bounds;
    return b ? b.min[1] - b.radius * 0.08 : 0;
  }

  // --- camera -------------------------------------------------------------------------------

  /** The distinct rigs in use. */
  protected get activeRigs(): readonly Rig[] {
    return this.rigs;
  }

  /** Fit every camera to the view's shape; 2-D also fits the data's bounding box at zoom 1. */
  protected fitFrustum(): void {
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
  protected rigState(rig: Rig): number[] {
    const offset = new Spherical().setFromVector3(rig.camera.position.clone().sub(rig.target));
    const zoom = rig.camera instanceof OrthographicCamera ? rig.camera.zoom : 1;
    return [rig.target.x, rig.target.y, rig.target.z, offset.radius, offset.phi, offset.theta, zoom];
  }

  protected applyRigState(rig: Rig, state: CameraState): void {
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

  /** Where the camera used last stands, to start another stage there; null before any points. */
  cameraState(): CameraState | null {
    const rig = this.active?.rig ?? this.rigs[0];
    if (!rig || !this.placed) return null;
    this.finishGlide(rig);
    return this.rigState(rig);
  }

  /** Glide (or, with reduced motion, jump) a rig to a state; then run `then`. */
  protected glide(rig: Rig, to: CameraState, then?: () => void): void {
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

  protected stepGlide(rig: Rig, now: number): void {
    const glide = rig.glide;
    if (!glide) return;
    this.applyRigState(rig, glide.tween.value(now));
    if (glide.tween.busy(now)) return;
    rig.glide = null;
    glide.then?.();
  }

  /** End a rig's glide at once, at its destination; for input that interrupts it. */
  protected finishGlide(rig: Rig): void {
    if (rig.glide) this.stepGlide(rig, Number.POSITIVE_INFINITY);
  }

  protected state(target: Vector3, position: Vector3, zoom: number): number[] {
    const offset = new Spherical().setFromVector3(position.clone().sub(target));
    return [target.x, target.y, target.z, offset.radius, offset.phi, offset.theta, zoom];
  }

  /** Back to the starting view. */
  reset(): void {
    const b = this.bounds;
    if (!b) return;
    const rect = this.views[0]?.rect;
    const distance = homeDistance(this.stageOptions.homeDistance ?? HOME_DISTANCE, rect ? rect.width / rect.height : 1);
    const to = this.flat
      ? this.state(new Vector3(b.middle[0], b.middle[1], 0), new Vector3(b.middle[0], b.middle[1], b.radius * 10), 1)
      : this.state(
          new Vector3(...b.center),
          new Vector3(...b.center).addScaledVector(HOME_DIRECTION, b.radius * distance),
          1,
        );
    for (const rig of this.activeRigs) this.glide(rig, to);
  }

  /** Center the cameras on a position and frame the region of `radius` around it. */
  protected focusOn(position: Vec3, radius: number): void {
    const b = this.bounds;
    if (!b) return;
    const target = new Vector3(...position);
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

  protected onWheel(view: V, event: WheelEvent): void {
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
  protected stepZoom(rig: Rig, dt: number): void {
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

  // --- pointer ------------------------------------------------------------------------------

  protected local(view: V, event: { clientX: number; clientY: number }): [number, number] {
    const box = view.els.root.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  protected ndc(view: V, x: number, y: number): [number, number] {
    return [(x / view.rect.width) * 2 - 1, -(y / view.rect.height) * 2 + 1];
  }

  /** Show a view's tooltip next to the pointer, or hide it. */
  protected showTip(view: V, lines: readonly string[] | null): void {
    const tip = view.els.tip;
    const p = this.pointer;
    const mine = p?.view === view && lines !== null;
    tip.hidden = !mine;
    if (!mine) return;
    tip.textContent = lines.join("\n");
    const left = Math.min(p.x + 14, view.rect.width - tip.offsetWidth - 8);
    const top = Math.min(p.y + 14, view.rect.height - tip.offsetHeight - 8);
    tip.style.transform = `translate(${Math.max(8, left)}px, ${Math.max(8, top)}px)`;
  }

  // --- frame --------------------------------------------------------------------------------

  protected measure(): void {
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

  protected ensureProjected(view: V): void {
    if (view.projected || !this.positions) return;
    const camera = view.rig.camera;
    camera.updateMatrixWorld();
    const { width, height } = view.rect;
    project(this.positions.array, camera, width, height, view.cloudXY);
    view.projected = true;
  }

  private tick = (time: number): void => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = this.lastTime ? Math.min(0.1, (time - this.lastTime) / MS_PER_SECOND) : 1 / 60;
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

  /** The world rectangle an orthographic camera shows: [minX, maxX, minY, maxY]. */
  private visibleRect(camera: Camera): [number, number, number, number] {
    const c = camera as OrthographicCamera;
    const w = c.right / c.zoom;
    const h = c.top / c.zoom;
    return [c.position.x - w, c.position.x + w, c.position.y - h, c.position.y + h];
  }

  private scale(view: V): ViewScale {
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
      this.prepare(view, scale, now);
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
  private updateAxes(view: V): void {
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
  private updateTicks(view: V, step: number): void {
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
      view.grid.dispose();
    }
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}

/** A camera for a 2-D or a 3-D stage, looking at the origin until the points place it. */
export function createRig(dim: 2 | 3): Rig {
  return {
    camera: dim === 2 ? new OrthographicCamera(-1, 1, 1, -1, 0.01, 100) : new PerspectiveCamera(FOV, 1, 0.01, 100),
    target: new Vector3(),
    zoomGoal: null,
    zoomAnchor: [0, 0],
    glide: null,
  };
}
