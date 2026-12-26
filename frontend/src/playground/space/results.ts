import type { Camera } from "three";
import { scene } from "../../theme";
import type { Encoding, Vec3 } from "./encoding";
import { LineLayer, type MarkItem, MarkLayer, type ViewScale } from "./layers";
import { Fader } from "./motion";
import { project } from "./picking";

/**
 * A search result in one view: a mark for each result and a line to it from the query. Another
 * result fades in over the last one. Both the side-by-side views and the projection draw it.
 */

const FADE_MS = 260;
const MARK_SIZE = 20;
const CELL_SIZE = 20;
/** How strongly a result is drawn while a newer one is on its way. */
export const STALE_ALPHA = 0.38;

interface MarkEntry extends MarkItem {
  key: string;
}

interface LinkEntry {
  key: string;
  from: Vec3;
  to: Vec3;
  color: string;
}

export class ResultLayers {
  private readonly marks = new MarkLayer(5);
  private readonly links = new LineLayer(4);
  private readonly markFader = new Fader<MarkEntry>(FADE_MS);
  private readonly linkFader = new Fader<LinkEntry>(FADE_MS);
  private positions = new Float32Array(0);
  /** What is drawn; null for nothing. */
  encoding: Encoding | null = null;
  /** Where each mark of the encoding is in the view, in pixels: x, y pairs that `project` fills. */
  screen = new Float32Array(0);

  get objects() {
    return [this.links.object, this.marks.object];
  }

  set(encoding: Encoding | null, now: number, snap: boolean): void {
    this.encoding = encoding;
    const marks: MarkEntry[] = (encoding?.marks ?? []).map((m) => ({
      key: m.key,
      position: m.position,
      color: m.color,
      shape: m.shape,
      // Unscanned cell centers stay in the background: there are many.
      alpha: m.category === "cell" ? 0.6 : 1,
      size: m.category.startsWith("cell") ? CELL_SIZE : MARK_SIZE,
    }));
    this.markFader.set(marks, now, snap);
    this.positions = Float32Array.from(marks.flatMap((m) => [...m.position]));
    this.screen = new Float32Array(marks.length * 2);
    const colorOf = new Map(encoding?.marks.map((m) => [m.id, m.color]) ?? []);
    this.linkFader.set(
      (encoding?.links ?? []).map((link) => ({
        key: link.key,
        from: link.from,
        to: link.to,
        color: colorOf.get(link.id) ?? scene.correct,
      })),
      now,
      snap,
    );
  }

  busy(now: number): boolean {
    return this.markFader.busy(now) || this.linkFader.busy(now);
  }

  /** Rewrite the marks and lines as they are at `now`, all of them at `strength`. */
  draw(now: number, strength: number): void {
    this.marks.set(
      this.markFader.frame(now).map(({ item, alpha }) => ({ ...item, alpha: item.alpha * alpha * strength })),
    );
    this.links.set(
      this.linkFader.frame(now).map(({ item, alpha, progress }) => ({
        from: item.from,
        // A new line grows out of the query towards its neighbor.
        to: [
          item.from[0] + (item.to[0] - item.from[0]) * progress,
          item.from[1] + (item.to[1] - item.from[1]) * progress,
          item.from[2] + (item.to[2] - item.from[2]) * progress,
        ],
        color: item.color,
        alpha: [0.18 * alpha * strength, 0.62 * alpha * strength],
      })),
    );
  }

  project(camera: Camera, width: number, height: number): void {
    project(this.positions, camera, width, height, this.screen);
  }

  setScale(scale: ViewScale): void {
    this.marks.setScale(scale);
  }

  dispose(): void {
    this.marks.dispose();
    this.links.dispose();
  }
}
