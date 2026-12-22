import type { BufferAttribute } from "three";
import { palette } from "../../theme";
import { type SpacePoints, type Vec3, vec3 } from "../space/encoding";
import { AuroraCloud, MarkLayer, type ViewScale } from "../space/layers";
import { Blend } from "../space/motion";
import { nearestIndex } from "../space/picking";
import { Stage, type StageOptions, type StageView, type ViewElements, createRig } from "../space/stage";

/**
 * The projection view: one stage (`space/stage.ts`) with every dot of a map colored by its score.
 * New scores move the colors, never the dots.
 */

const PICK_RADIUS_PX = 10;
/** How long the colors take to reach new scores. */
const RECOLOR_MS = 420;

export interface ProjectionEngineOptions extends StageOptions {
  /** The tooltip of a dot. */
  describe: (row: number) => string[];
}

interface View extends StageView {
  cloud: AuroraCloud | null;
  hover: MarkLayer;
}

export class ProjectionEngine extends Stage<View> {
  private blend = new Blend(0, RECOLOR_MS);
  /** The colors moved on the last frame: draw their end state once more. */
  private recoloring = false;
  private hovered = -1;

  constructor(
    stage: HTMLElement,
    els: ViewElements,
    private readonly options: ProjectionEngineOptions,
  ) {
    super(stage, [createRig(options.dim)], options);
    this.start(this.rigs.map((rig) => this.createView(els, rig)));
  }

  private createView(els: ViewElements, rig: (typeof this.rigs)[number]): View {
    const view: View = { ...this.createStageView(els, rig), cloud: null, hover: new MarkLayer(7) };
    view.scene.add(view.hover.object);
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
    this.hovered = -1;
    this.hoverDirty = true;
    this.dirty = true;
  }

  protected createCloud(positions: BufferAttribute, worldSize: number): AuroraCloud {
    return new AuroraCloud(positions, worldSize, this.blend);
  }

  /** One score from 0 to 1 per dot; null while they are not known. */
  setScores(scores: Float32Array | null): void {
    this.blend.set(scores ?? [], performance.now(), this.reduced);
    for (const view of this.views) view.cloud?.update();
    this.recoloring = true;
    this.hoverDirty = true;
    this.dirty = true;
  }

  // --- input --------------------------------------------------------------------------------

  private onKey(event: KeyboardEvent): void {
    if (event.key === "r" || event.key === "R") this.reset();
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
    return redraw;
  }

  protected updateHover(): void {
    this.hoverDirty = false;
    const p = this.pointer;
    const row = p ? this.dotAt(p.view, p.x, p.y) : -1;
    const at: Vec3 | null = row >= 0 ? vec3(this.points?.points[row]) : null;
    for (const view of this.views) {
      this.showTip(view, row >= 0 ? this.options.describe(row) : null);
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
    view.hover.setScale(scale);
  }

  override dispose(): void {
    for (const view of this.views) view.hover.dispose();
    super.dispose();
  }
}
