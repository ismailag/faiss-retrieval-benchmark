import type { BufferAttribute } from "three";
import type { SearchResponse } from "../../api";
import { scene } from "../../theme";
import type { Relevance } from "../relevance";
import {
  type Mark,
  type SpacePoints,
  type Toggle,
  type Vec3,
  describePoint,
  describeRelevance,
  dotOf,
  encode,
  isStale,
  placeOf,
  vec3,
} from "../space/encoding";
import { AuroraCloud, LineLayer, type MarkItem, MarkLayer, QueryLayer, type ViewScale } from "../space/layers";
import { BREATH_FRAME_MS, Blend, Fader, Tween, breath } from "../space/motion";
import { nearestIndex } from "../space/picking";
import { ResultLayers, STALE_ALPHA } from "../space/results";
import { Stage, type StageOptions, type StageView, type ViewElements, createRig } from "../space/stage";

import type { Group, Neighbor } from "./scores";

/**
 * The projection view: one stage (`space/stage.ts`) with every dot of a map colored by its score,
 * the search on it with the marks of the side-by-side views, and one selected dot with lines to its
 * neighbors. New scores move the colors, never the dots.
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
/** The search stays in the background while a dot is inspected: both have rings and lines. */
const BEHIND_ALPHA = 0.15;
const STRENGTH_MS = 160;

/** Outlines, so the dot's own color stays visible inside; each group has its own shape. */
export const GROUP_STYLE: Record<Group, { color: string; shape: MarkItem["shape"]; size: number }> = {
  preserved: { color: scene.ink, shape: "hover", size: 17 },
  displaced: { color: scene.missed, shape: "ring", size: 28 },
  false: { color: scene.approxOnly, shape: "diamondOutline", size: 24 },
};

/** How strongly k neighbors are drawn: many fade and shrink, so they never cover the colors. */
export function neighborStrength(k: number): { mark: number; line: number; size: number } {
  const share = Math.min(1, 10 / Math.max(1, k));
  return { mark: 0.95 * share ** 0.35, line: 0.5 * share ** 0.5, size: share ** 0.12 };
}

/** A search as the map draws it. */
export interface DrawnSearch {
  /** Missing until this map has an answer. */
  result: SearchResponse | undefined;
  /** The result belongs to an earlier request; it dims. */
  pending: boolean;
  /** Where the query lies on the map. */
  query: readonly number[];
  hidden: ReadonlySet<Toggle>;
  /** Set while the colors show how relevant the results are, and not how good the map is. */
  relevance?: Relevance;
}

/** How strongly a search is drawn: less behind an inspected dot, and while it is not up to date. */
export function searchStrength({ result, pending, query }: DrawnSearch, inspecting: boolean): number {
  if (inspecting) return BEHIND_ALPHA;
  return isStale({ result, pending, dragging: false, query }) ? STALE_ALPHA : 1;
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
  /** The pointer is over the mark of the result with this id; null when it leaves it. */
  onHover: (id: number | null) => void;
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
  results: ResultLayers;
  queryHalo: QueryLayer;
  query: QueryLayer;
}

export class ProjectionEngine extends Stage<View> {
  private blend = new Blend(0, RECOLOR_MS);
  /** The colors moved on the last frame: draw their end state once more. */
  private recoloring = false;
  private hoverKey = "";
  /** The result under the pointer, as last reported. */
  private hovered: number | null = null;
  /** The result that the page points at, outside the view. */
  private highlighted: number | null = null;
  private pressed: { x: number; y: number } | null = null;
  private selection: Selection | null = null;
  private neighbors = new Fader<NeighborEntry>(NEIGHBOR_MS);
  private neighborsDirty = false;
  private search: DrawnSearch | null = null;
  private readonly strength = new Tween([1], STRENGTH_MS);
  private searchDirty = false;
  private lastBreath = 0;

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
      results: new ResultLayers(),
      queryHalo: new QueryLayer("halo"),
      query: new QueryLayer("core"),
    };
    view.scene.add(
      view.halo.object,
      view.queryHalo.object,
      ...view.results.objects,
      view.links.object,
      view.marks.object,
      view.hover.object,
      view.query.object,
    );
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
    // Equal to no key, so the next hover update redraws or removes the ring of the old map.
    this.hoverKey = "old map";
    this.applySearch();
  }

  /** Draw a search on the map; null for none. */
  setSearch(search: DrawnSearch | null): void {
    this.search = search;
    this.applySearch();
  }

  /** Put the hover ring on the result with this id while the pointer is on no dot; null: on none. */
  setHighlight(id: number | null): void {
    this.highlighted = id;
    this.hoverDirty = true;
  }

  private applySearch(): void {
    const now = performance.now();
    const result = this.search?.result;
    // The scores color the dots here, so the cells of an IVF search are in the side-by-side views.
    const encoding =
      this.points && this.search && result
        ? encode("approx", this.points, { ...result, ivf: null }, this.search.hidden, this.search.relevance)
        : null;
    for (const view of this.views) {
      view.results.set(encoding, now, this.reduced);
      view.projected = false;
    }
    this.applyStrength(now);
    this.hoverDirty = true;
  }

  private applyStrength(now: number): void {
    if (this.search) this.strength.set([searchStrength(this.search, this.selection !== null)], now, this.reduced);
    this.searchDirty = true;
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
    this.applyStrength(now);
  }

  private get queryAt(): Vec3 | null {
    return this.search?.query.length ? vec3(this.search.query) : null;
  }

  private get selectedAt(): Vec3 | null {
    const point = this.selection && this.points?.points[this.selection.row];
    return point ? vec3(point) : null;
  }

  /** Center on the selected dot and frame its k nearest dots; without one, center on the query. */
  focus(): void {
    const at = this.selectedAt;
    if (!at) {
      const query = this.queryAt;
      if (query) this.focusOn(query, 0);
      return;
    }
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
    const [x, y] = this.local(view, event);
    const mark = this.markAt(view, x, y);
    const row = mark && this.points ? dotOf(this.points, mark.id) : this.dotAt(view, x, y);
    // A result that the map does not draw as a dot has a mark, but nothing to inspect.
    if (row >= 0 || !mark) this.options.onSelect(row >= 0 ? row : null);
  }

  /** The dot under the pointer, or -1. */
  private dotAt(view: View, x: number, y: number): number {
    this.ensureProjected(view);
    return nearestIndex(view.cloudXY, x, y, PICK_RADIUS_PX);
  }

  /** The mark of a result under the pointer; none while the search is behind an inspected dot. */
  private markAt(view: View, x: number, y: number): Mark | undefined {
    if (this.selection) return undefined;
    this.ensureProjected(view);
    return view.results.encoding?.marks[nearestIndex(view.results.screen, x, y, PICK_RADIUS_PX)];
  }

  // --- frame --------------------------------------------------------------------------------

  protected override ensureProjected(view: View): void {
    if (view.projected || !this.positions) return;
    super.ensureProjected(view);
    view.results.project(view.rig.camera, view.rect.width, view.rect.height);
  }

  protected animate(now: number): boolean {
    const busy = this.blend.busy(now);
    const redraw = busy || this.recoloring;
    this.recoloring = busy;
    const neighbors = this.drawNeighbors(now);
    const search = this.drawSearch(now);
    // The breathing halo needs few frames: it is slow.
    const breathes = !this.reduced && this.queryAt !== null && now - this.lastBreath >= BREATH_FRAME_MS;
    if (breathes) this.lastBreath = now;
    return neighbors || search || redraw || breathes;
  }

  /** Rewrite the marks and lines of the search while they change; true if it did. */
  private drawSearch(now: number): boolean {
    if (!this.searchDirty) return false;
    // After the last step of a transition, its end state is still drawn once.
    this.searchDirty = this.strength.busy(now) || this.views.some((view) => view.results.busy(now));
    for (const view of this.views) view.results.draw(now, this.strength.value(now)[0] ?? 1);
    return true;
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
      if (from) marks.push({ position: from, color: scene.query, shape: "hover", alpha: 1, size: 28 });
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
    let key = "";
    let lines: string[] | null = null;
    let at: Vec3 | null = null;
    let hovered: number | null = null;
    if (p && this.points) {
      const mark = this.markAt(p.view, p.x, p.y);
      const row = mark ? dotOf(this.points, mark.id) : this.dotAt(p.view, p.x, p.y);
      if (mark) {
        hovered = mark.id;
        key = `mark:${mark.key}`;
        at = mark.position;
        lines = describePoint("approx", this.points, this.search?.result, mark.id);
        const relevance = this.search?.relevance;
        if (relevance) lines.push(describeRelevance(relevance, mark.id));
        // The first line of both names the same vector.
        else if (row >= 0) lines.push(...this.options.describe(row).slice(1));
      } else if (row >= 0) {
        key = `dot:${row}`;
        at = vec3(this.points.points[row]);
        // The inspector already describes the selected dot; a tip would cover its neighbors.
        if (row !== this.selection?.row) lines = this.options.describe(row);
      }
    }
    for (const view of this.views) {
      this.showTip(view, lines);
      view.els.root.style.cursor = at ? "pointer" : "";
    }
    if (hovered !== this.hovered) {
      this.hovered = hovered;
      this.options.onHover(hovered);
    }
    if (key === "" && this.highlighted !== null) {
      at = placeOf(this.views[0]?.results.encoding?.marks ?? [], this.highlighted);
      if (at) key = `list:${this.highlighted}:${at.join()}`;
    }
    if (key === this.hoverKey) return;
    this.hoverKey = key;
    for (const view of this.views) {
      view.hover.set(at ? [{ position: at, color: scene.query, shape: "hover", alpha: 0.85, size: 22 }] : []);
    }
    this.dirty = true;
  }

  protected prepare(view: View, scale: ViewScale, now: number): void {
    view.cloud?.setTime(now);
    for (const layer of [view.hover, view.marks, view.halo, view.results, view.queryHalo, view.query]) {
      layer.setScale(scale);
    }
    view.halo.set(this.selectedAt, 0, 0);
    const pulse = this.reduced ? 0 : breath(now);
    for (const part of [view.queryHalo, view.query]) part.set(this.queryAt, 0, pulse);
  }

  override dispose(): void {
    for (const view of this.views) {
      for (const layer of [
        view.hover,
        view.marks,
        view.links,
        view.halo,
        view.results,
        view.queryHalo,
        view.query,
      ]) {
        layer.dispose();
      }
    }
    super.dispose();
  }
}
