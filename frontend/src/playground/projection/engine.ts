import type { BufferAttribute } from "three";
import { palette } from "../../theme";
import { type SpacePoints, type Vec3, vec3 } from "../space/encoding";
import { AuroraCloud, LineLayer, type MarkItem, MarkLayer, QueryLayer, type ViewScale } from "../space/layers";
import { Blend, Fader } from "../space/motion";
import { nearestIndex } from "../space/picking";
import { Stage, type StageOptions, type StageView, type ViewElements, createRig } from "../space/stage";

import type { Group, Neighbor } from "./scores";

/**
 * The projection view: one stage (`space/stage.ts`) with every dot of a map colored by its score,
 * and one selected dot with lines to its neighbors. New scores move the colors, never the dots.
 */

const PICK_RADIUS_PX = 10;
/** The whole cloud fits: the farthest point is one radius from the center. */
const HOME_DISTANCE = 2.9;
/** The one wide view has room for larger dots, whose color is easier to read. */
const DOT_SCALE = { flat: 1.7, deep: 1.4 };
/** How long the colors take to reach new scores. */
const RECOLOR_MS = 420;
/** Neighbors come and go faster than one step of playing k (KTimeline). */
const NEIGHBOR_MS = 200;
const DRAG_TOLERANCE_PX = 4;

/** Outlines, so the dot's own color stays visible inside; each group has its own shape. */
export const GROUP_STYLE: Record<Group, { color: string; shape: MarkItem["shape"]; size: number }> = {
  preserved: { color: palette.ink, shape: "hover", size: 17 },
  displaced: { color: palette.missed, shape: "ring", size: 28 },
  false: { color: palette.approxOnly, shape: "diamondOutline", size: 24 },
};

/** How strongly k neighbors are drawn: many fade and shrink, so they never cover the colors. */
export function neighborStrength(k: number): { mark: number; line: number; size: number } {
  const share = Math.min(1, 10 / Math.max(1, k));
  return { mark: 0.95 * share ** 0.35, line: 0.5 * share ** 0.5, size: share ** 0.12 };
}

export interface Selection {
  row: number;
  /** Empty until the server has answered. */
  neighbors: readonly Neighbor[];
  k: number;
}

export interface ProjectionEngineOptions extends StageOptions {
  /** The tooltip of a dot. */
  describe: (row: number) => string[];
  /** The reader clicked a dot, or (null) empty space or Escape. */
  onSelect: (row: number | null) => void;
}

interface NeighborEntry {
  key: string;
  to: Vec3;
  group: Group;
}

interface View extends StageView {
  cloud: AuroraCloud | null;
  hover: MarkLayer;
  marks: MarkLayer;
  links: LineLayer;
  halo: QueryLayer;
}

export class ProjectionEngine extends Stage<View> {
  private blend = new Blend(0, RECOLOR_MS);
  /** The colors moved on the last frame: draw their end state once more. */
  private recoloring = false;
  private hovered = -1;
  private pressed: { x: number; y: number } | null = null;
  private selection: Selection | null = null;
  private neighbors = new Fader<NeighborEntry>(NEIGHBOR_MS);
  private neighborsDirty = false;

  constructor(
    stage: HTMLElement,
    els: ViewElements,
    private readonly options: ProjectionEngineOptions,
  ) {
    super(stage, [createRig(options.dim)], { ...options, homeDistance: HOME_DISTANCE });
    this.start(this.rigs.map((rig) => this.createView(els, rig)));
  }

  private createView(els: ViewElements, rig: (typeof this.rigs)[number]): View {
    const view: View = {
      ...this.createStageView(els, rig),
      cloud: null,
      hover: new MarkLayer(7),
      marks: new MarkLayer(5),
      links: new LineLayer(4),
      halo: new QueryLayer("halo"),
    };
    view.scene.add(view.halo.object, view.links.object, view.marks.object, view.hover.object);
    this.listen(els.root, "pointerdown", (event) => {
      this.active = view;
      this.finishGlide(view.rig);
      this.pressed = event.button === 0 ? { x: event.clientX, y: event.clientY } : null;
    });
    this.listen(els.root, "pointerup", (event) => this.onUp(view, event));
    this.listen(els.root, "pointermove", (event) => {
      const [x, y] = this.local(view, event);
      // No hover while a button is down: the view is rotating or panning.
      this.pointer = event.buttons === 0 ? { view, x, y } : null;
      this.hoverDirty = true;
    });
    this.listen(els.root, "keydown", (event) => this.onKey(event));
    this.listenToView(view);
    return view;
  }

  // --- data ---------------------------------------------------------------------------------

  setPoints(points: SpacePoints): void {
    if (points === this.points) return;
    this.blend = new Blend(points.points.length, RECOLOR_MS);
    this.replacePoints(points);
    // Equal to no row, so the next hover update redraws or removes the ring of the old map.
    this.hovered = Number.NaN;
    this.hoverDirty = true;
    this.dirty = true;
  }

  protected createCloud(positions: BufferAttribute, worldSize: number): AuroraCloud {
    return new AuroraCloud(positions, worldSize * (this.flat ? DOT_SCALE.flat : DOT_SCALE.deep), this.blend);
  }

  /** One score from 0 to 1 per dot; null while they are not known. */
  setScores(scores: Float32Array | null): void {
    this.blend.set(scores ?? [], performance.now(), this.reduced);
    for (const view of this.views) view.cloud?.update();
    this.recoloring = true;
    this.hoverDirty = true;
    this.dirty = true;
  }

  /** Draw a selected dot and its neighbors at k; null for none. */
  setSelection(selection: Selection | null): void {
    const now = performance.now();
    const moved = selection?.row !== this.selection?.row;
    this.selection = selection;
    const entries = (selection?.neighbors ?? []).map((n) => ({
      key: `${n.group}:${n.id}`,
      to: vec3(this.points?.points[n.id]),
      group: n.group,
    }));
    // The lines start at the selected dot, so another selection replaces them at once.
    this.neighbors.set(entries, now, this.reduced || moved);
    this.neighborsDirty = true;
    this.hoverDirty = true;
    this.dirty = true;
  }

  private get selectedAt(): Vec3 | null {
    const point = this.selection && this.points?.points[this.selection.row];
    return point ? vec3(point) : null;
  }

  /** Center on the selected dot and frame its k nearest dots. */
  focus(): void {
    const at = this.selectedAt;
    if (!at) return;
    let radius = 0;
    for (const n of this.selection?.neighbors ?? []) {
      if (n.group === "displaced") continue;
      const p = vec3(this.points?.points[n.id]);
      radius = Math.max(radius, Math.hypot(p[0] - at[0], p[1] - at[1], p[2] - at[2]));
    }
    this.focusOn(at, radius);
  }

  // --- input --------------------------------------------------------------------------------

  private onKey(event: KeyboardEvent): void {
    if (event.key === "r" || event.key === "R") this.reset();
    if (event.key === "f" || event.key === "F") this.focus();
    if (event.key === "Escape") this.options.onSelect(null);
  }

  private onUp(view: View, event: PointerEvent): void {
    const pressed = this.pressed;
    this.pressed = null;
    // A drag rotates or pans the view; only a click without movement selects.
    if (!pressed || Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) > DRAG_TOLERANCE_PX) return;
    const row = this.dotAt(view, ...this.local(view, event));
    this.options.onSelect(row >= 0 ? row : null);
  }

  /** The dot under the pointer, or -1. */
  private dotAt(view: View, x: number, y: number): number {
    this.ensureProjected(view);
    return nearestIndex(view.cloudXY, x, y, PICK_RADIUS_PX);
  }

  // --- frame --------------------------------------------------------------------------------

  protected animate(now: number): boolean {
    const busy = this.blend.busy(now);
    const redraw = busy || this.recoloring;
    this.recoloring = busy;
    return this.drawNeighbors(now) || redraw;
  }

  /** Rewrite the neighbors' marks and lines while they change; true if it did. */
  private drawNeighbors(now: number): boolean {
    if (!this.neighborsDirty) return false;
    // After the last step of a transition, its end state is still drawn once.
    this.neighborsDirty = this.neighbors.busy(now);
    const from = this.selectedAt;
    const shown = from ? this.neighbors.frame(now) : [];
    const strength = neighborStrength(this.selection?.k ?? 1);
    for (const view of this.views) {
      const marks: MarkItem[] = shown.map(({ item, alpha }) => ({
        ...GROUP_STYLE[item.group],
        size: GROUP_STYLE[item.group].size * strength.size,
        position: item.to,
        alpha: alpha * strength.mark,
      }));
      if (from) marks.push({ position: from, color: palette.query, shape: "hover", alpha: 1, size: 28 });
      view.marks.set(marks);
      view.links.set(
        from
          ? shown.map(({ item, alpha }) => ({
              from,
              to: item.to,
              color: GROUP_STYLE[item.group].color,
              alpha: [alpha * strength.line * 0.4, alpha * strength.line] as [number, number],
            }))
          : [],
      );
    }
    return true;
  }

  protected updateHover(): void {
    this.hoverDirty = false;
    const p = this.pointer;
    const row = p ? this.dotAt(p.view, p.x, p.y) : -1;
    const at: Vec3 | null = row >= 0 ? vec3(this.points?.points[row]) : null;
    for (const view of this.views) {
      // The inspector already describes the selected dot; a tip would cover its neighbors.
      this.showTip(view, row >= 0 && row !== this.selection?.row ? this.options.describe(row) : null);
      view.els.root.style.cursor = at ? "pointer" : "";
    }
    if (row === this.hovered) return;
    this.hovered = row;
    for (const view of this.views) {
      view.hover.set(at ? [{ position: at, color: palette.query, shape: "hover", alpha: 0.85, size: 22 }] : []);
    }
    this.dirty = true;
  }

  protected prepare(view: View, scale: ViewScale, now: number): void {
    view.cloud?.setTime(now);
    for (const layer of [view.hover, view.marks, view.halo]) layer.setScale(scale);
    view.halo.set(this.selectedAt, 0, 0);
  }

  override dispose(): void {
    for (const view of this.views) {
      for (const layer of [view.hover, view.marks, view.links, view.halo]) layer.dispose();
    }
    super.dispose();
  }
}
