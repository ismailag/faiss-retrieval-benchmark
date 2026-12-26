import { type BufferAttribute, Vector3 } from "three";
import type { SearchResponse } from "../../api";
import { scene } from "../../theme";
import {
  type Encoding,
  type Mode,
  type SpacePoints,
  type Toggle,
  type Vec3,
  describeCell,
  describePoint,
  encode,
  idOf,
  isCell,
  isStale,
  placeOf,
  vec3,
} from "./encoding";
import { Cloud, LineLayer, type MarkItem, MarkLayer, QueryLayer, SphereLayer, type ViewScale } from "./layers";
import { Fader, Tween } from "./motion";
import { dragTo, pick, project, rayPlane } from "./picking";
import { type Rig, Stage, type StageOptions, type StageView, type ViewElements, createRig } from "./stage";

/**
 * Exact and approximate search side by side: two views of one stage (`stage.ts`), sharing one set
 * of point positions on the GPU. Synced views share one camera rig; unsynced, the approximate
 * view gets its own. React owns the DOM around it; this class owns what the views draw and their
 * input, and reports a new query through `onQuery`.
 */

const DRAG_TOLERANCE_PX = 4;
const PICK_RADIUS_PX = 9;
const QUERY_GRAB_PX = 14;
const STALE_ALPHA = 0.38;
const MARK_SIZE = 20;
const CELL_SIZE = 20;
/** Transition lengths, in milliseconds. */
const FADE_MS = 260;
const RADIUS_MS = 300;
const STALE_MS = 160;
const HOVER_MS = 150;
/** The query's halo breathes once in this many milliseconds, drawn at about 30 frames a second. */
const BREATH_MS = 2800;
const BREATH_FRAME_MS = 33;

export interface EngineOptions extends StageOptions {
  onQuery: (query: number[]) => void;
  /** The pointer is over the mark of the result with this id; null when it leaves it. */
  onHover: (id: number | null) => void;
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

interface View extends StageView {
  mode: Mode;
  cloud: Cloud | null;
  marks: MarkLayer;
  hover: MarkLayer;
  links: LineLayer;
  sphereLayer: SphereLayer;
  halo: QueryLayer;
  query: QueryLayer;
  drop: LineLayer;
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
  markXY: Float32Array;
}

interface Drag {
  view: View;
  start: Vec3;
  from: [number, number];
  vertical: boolean;
}

export class Engine extends Stage<View> {
  private synced = true;
  private result: SearchResponse | undefined;
  private pending = false;
  private requested: number[] = [];
  private hidden: ReadonlySet<Toggle> = new Set();
  private live: Vec3 | null = null;
  private drag: Drag | null = null;
  private pressed: { x: number; y: number } | null = null;
  private hoverKey = "";
  /** The result under the pointer, as last reported. */
  private hovered: number | null = null;
  /** The result that the page points at, outside the views. */
  private highlighted: number | null = null;
  private queryHover = 0;
  private readonly staleAlpha = new Tween([1], STALE_MS);
  private readonly hover = new Tween([0], HOVER_MS);
  private layersDirty = true;
  /** The stale dimming or the query hover changed on the last frame. */
  private shading = false;
  private lastBreath = 0;

  constructor(
    stage: HTMLElement,
    elements: Record<Mode, ViewElements>,
    private readonly options: EngineOptions,
  ) {
    // The first rig serves both views while synced; the second one the approximate view otherwise.
    super(stage, [createRig(options.dim), createRig(options.dim)], options);
    this.start((["exact", "approx"] as const).map((mode) => this.createView(mode, elements[mode])));
  }

  private createView(mode: Mode, els: ViewElements): View {
    const view: View = {
      ...this.createStageView(els, this.rig(0)),
      mode,
      cloud: null,
      marks: new MarkLayer(5),
      hover: new MarkLayer(7),
      links: new LineLayer(4),
      sphereLayer: new SphereLayer(this.flat),
      halo: new QueryLayer("halo"),
      query: new QueryLayer("core"),
      drop: new LineLayer(6),
      encoding: null,
      markFader: new Fader<MarkEntry>(FADE_MS),
      linkFader: new Fader<LinkEntry>(FADE_MS),
      radius: new Tween([0], RADIUS_MS),
      sphereAlpha: new Tween([0], FADE_MS),
      sphere: null,
      animating: false,
      markPositions: new Float32Array(0),
      markXY: new Float32Array(0),
    };
    view.scene.add(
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
    this.listenToView(view);
    this.listen(root, "keydown", (event) => this.onKey(view, event));
    return view;
  }

  private rig(index: 0 | 1): Rig {
    const rig = this.rigs[index];
    if (!rig) throw new Error(`the stage has no rig ${index}`);
    return rig;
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
  protected override get activeRigs(): readonly Rig[] {
    return this.synced ? [this.rig(0)] : this.rigs;
  }

  // --- data ---------------------------------------------------------------------------------

  setPoints(points: SpacePoints): void {
    if (this.replacePoints(points)) this.applyResult();
  }

  protected createCloud(positions: BufferAttribute, worldSize: number): Cloud {
    return new Cloud(positions, worldSize);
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

  /** Put the hover ring on the result with this id while the pointer is on no point; null: on none. */
  setHighlight(id: number | null): void {
    this.highlighted = id;
    this.hoverDirty = true;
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
        // Unscanned cell centers stay in the background: there are many.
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
          color: colorOf.get(link.id) ?? scene.correct,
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

  protected animate(now: number): boolean {
    const busy = this.animateLayers(now);
    // The breathing halo needs few frames: it is slow.
    if (this.reduced || !this.queryPosition || now - this.lastBreath < BREATH_FRAME_MS) return busy;
    this.lastBreath = now;
    return true;
  }

  /**
   * Advance the transitions and rewrite the layers they change; true while any runs. The frame
   * after a transition ends is written too: a long frame (a shader compiling) can skip the
   * transition's last steps, and its end state must still be drawn.
   */
  private animateLayers(now: number): boolean {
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

  /** Center the view on the query and frame its search region. */
  focus(): void {
    const q = this.queryPosition;
    if (!q) return;
    this.focusOn(q, this.stale ? 0 : (this.views[0]?.encoding?.sphere?.radius ?? 0));
  }

  /**
   * Sync both views to one camera, or give each its own. Turned on again, the other view's
   * camera glides to the camera of the view used last, and then both share it.
   */
  setSync(on: boolean): void {
    if (on === this.synced) return;
    const [shared, second] = [this.rig(0), this.rig(1)];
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

  // --- input --------------------------------------------------------------------------------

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

  protected override ensureProjected(view: View): void {
    if (view.projected || !this.positions) return;
    super.ensureProjected(view);
    project(view.markPositions, view.rig.camera, view.rect.width, view.rect.height, view.markXY);
  }

  protected updateHover(): void {
    this.hoverDirty = false;
    const p = this.pointer;
    let key = "";
    let lines: string[] | null = null;
    let at: Vec3 | null = null;
    let overQuery = false;
    let hovered: number | null = null;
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
          const cell = isCell(mark);
          if (!cell) hovered = mark.id;
          key = `${view.mode}:${mark.key}`;
          lines = cell ? describeCell(this.result, mark.id) : describePoint(view.mode, this.points, this.result, mark.id);
          at = mark.position;
        } else if (hit?.kind === "point") {
          key = `${view.mode}:point:${hit.index}`;
          lines = describePoint(view.mode, this.points, this.result, idOf(this.points, hit.index));
          at = vec3(this.points.points[hit.index]);
        }
      }
    }
    for (const view of this.views) {
      this.showTip(view, lines);
      const cursor = overQuery ? "move" : at ? "pointer" : this.flat ? "crosshair" : "";
      view.els.root.style.cursor = p?.view === view ? cursor : "";
    }
    if (hovered !== this.hovered) {
      this.hovered = hovered;
      this.options.onHover(hovered);
    }
    if (key === "" && this.highlighted !== null) {
      const id = this.highlighted;
      at = this.views.map((view) => placeOf(view.encoding?.marks ?? [], id)).find((place) => place !== null) ?? null;
      if (at) key = `list:${id}:${at.join()}`;
    }
    if (key !== this.hoverKey || (overQuery ? 1 : 0) !== this.queryHover) {
      this.hoverKey = key;
      this.queryHover = overQuery ? 1 : 0;
      this.hover.set([this.queryHover], performance.now(), this.reduced);
      for (const view of this.views) {
        view.hover.set(at ? [{ position: at, color: scene.query, shape: "hover", alpha: 0.85, size: 22 }] : []);
      }
      this.dirty = true;
    }
  }

  protected prepare(view: View, scale: ViewScale, now: number): void {
    const pulse = this.reduced ? 0 : 0.5 + 0.5 * Math.sin((now / BREATH_MS) * Math.PI * 2);
    const q = this.queryPosition;
    const level = this.floorLevel;
    const dropping = !this.flat && q !== null && (this.drag !== null || this.queryHover > 0);
    view.marks.setScale(scale);
    view.hover.setScale(scale);
    const hover = this.hover.value(now)[0] ?? 0;
    for (const part of [view.halo, view.query]) {
      part.setScale(scale);
      part.set(q, hover, pulse);
    }
    view.drop.set(
      dropping && q
        ? [{ from: q, to: [q[0], level, q[2]], color: scene.query, alpha: [0.55, 0.08] }]
        : [],
    );
  }

  override dispose(): void {
    for (const view of this.views) {
      view.marks.dispose();
      view.hover.dispose();
      view.links.dispose();
      view.sphereLayer.dispose();
      view.halo.dispose();
      view.query.dispose();
      view.drop.dispose();
    }
    super.dispose();
  }
}
