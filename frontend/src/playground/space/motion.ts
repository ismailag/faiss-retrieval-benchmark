/**
 * Short transitions for the vector space. They animate how a result appears, never what it
 * says: a new value either eases in from the last settled one, or replaces it at once. It
 * replaces it at once when the caller asks to snap (reduced motion, a drag in progress) and
 * when a new target arrives while a transition still runs, so fast input never shows a blend
 * of two results.
 */

export type Easing = (t: number) => number;

export const easeOut: Easing = (t) => 1 - (1 - t) ** 3;
export const easeInOut: Easing = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** The query's halo breathes once in this many milliseconds, drawn at about 30 frames a second. */
const BREATH_MS = 2800;
export const BREATH_FRAME_MS = 33;

/** How far the halo has breathed out, from 0 to 1. */
export const breath = (now: number): number => 0.5 + 0.5 * Math.sin((now / BREATH_MS) * Math.PI * 2);

/** Numbers that move to a target over `duration` milliseconds. */
export class Tween {
  private from: number[];
  private to: number[];
  private start = Number.NEGATIVE_INFINITY;

  constructor(
    value: readonly number[],
    private readonly duration: number,
    private readonly ease: Easing = easeOut,
  ) {
    this.from = [...value];
    this.to = [...value];
  }

  busy(now: number): boolean {
    return now - this.start < this.duration && this.from.some((v, i) => v !== this.to[i]);
  }

  set(target: readonly number[], now: number, snap: boolean): void {
    if (target.length === this.to.length && target.every((v, i) => v === this.to[i])) return;
    if (snap || this.busy(now)) {
      this.from = [...target];
      this.to = [...target];
      this.start = Number.NEGATIVE_INFINITY;
      return;
    }
    this.from = [...this.to];
    this.to = [...target];
    this.start = now;
  }

  value(now: number): number[] {
    const p = (now - this.start) / this.duration;
    if (p >= 1) return [...this.to];
    const e = this.ease(Math.max(0, p));
    return this.from.map((v, i) => v + ((this.to[i] ?? v) - v) * e);
  }
}

/**
 * Many values that ease to new ones together, blended on the GPU from `from`, `to` and
 * `progress`. Unlike a `Tween`, a new target that arrives midway starts from the values on
 * screen: these transitions only move colors, so a blend never shows a wrong position.
 */
export class Blend {
  readonly from: Float32Array;
  readonly to: Float32Array;
  private start = Number.NEGATIVE_INFINITY;

  /** Every value starts as NO_VALUE. */
  constructor(
    size: number,
    private readonly duration: number,
  ) {
    this.from = new Float32Array(size).fill(NO_VALUE);
    this.to = new Float32Array(size).fill(NO_VALUE);
  }

  /** 0 at the start of the transition, 1 from its end on. */
  progress(now: number): number {
    return easeOut(Math.min(1, Math.max(0, (now - this.start) / this.duration)));
  }

  busy(now: number): boolean {
    return now - this.start < this.duration;
  }

  set(target: ArrayLike<number>, now: number, snap: boolean): void {
    const p = this.progress(now);
    for (let i = 0; i < this.to.length; i++) {
      const from = this.from[i] ?? NO_VALUE;
      const to = this.to[i] ?? NO_VALUE;
      const next = target[i] ?? NO_VALUE;
      // A value that was missing has nothing to ease from: it counts as settled.
      this.from[i] = snap ? next : from === NO_VALUE || to === NO_VALUE ? to : from + (to - from) * p;
      this.to[i] = next;
    }
    this.start = snap ? Number.NEGATIVE_INFINITY : now;
  }
}

/** A value that is not known yet, in a `Blend`. */
export const NO_VALUE = -1;

export interface Shown<T> {
  item: T;
  /** 0 to 1: fades in when the item appears, out when it leaves. */
  alpha: number;
  /** 0 to 1 while the item appears, then 1. */
  progress: number;
}

interface Entry<T> {
  item: T;
  from: number;
  to: number;
  start: number;
}

/** Items that fade in when they appear in a set and fade out when they leave it, by key. */
export class Fader<T extends { key: string }> {
  private entries = new Map<string, Entry<T>>();

  constructor(private readonly duration: number) {}

  private progress(entry: Entry<T>, now: number): number {
    return Math.min(1, Math.max(0, (now - entry.start) / this.duration));
  }

  busy(now: number): boolean {
    for (const entry of this.entries.values()) {
      if (entry.from !== entry.to && this.progress(entry, now) < 1) return true;
    }
    return false;
  }

  set(items: readonly T[], now: number, snap: boolean): void {
    if (snap || this.busy(now)) {
      this.entries = new Map(
        items.map((item) => [item.key, { item, from: 1, to: 1, start: Number.NEGATIVE_INFINITY }]),
      );
      return;
    }
    const next = new Map(items.map((item) => [item.key, item]));
    for (const [key, entry] of this.entries) {
      const item = next.get(key);
      if (item) {
        entry.item = item;
        // Not busy, so an entry that was leaving has left; it fades in again from 0.
        if (entry.to === 0) Object.assign(entry, { from: 0, to: 1, start: now });
      } else if (entry.to !== 0) {
        Object.assign(entry, { from: 1, to: 0, start: now });
      }
    }
    for (const [key, item] of next) {
      if (!this.entries.has(key)) this.entries.set(key, { item, from: 0, to: 1, start: now });
    }
  }

  frame(now: number): Shown<T>[] {
    const shown: Shown<T>[] = [];
    for (const [key, entry] of this.entries) {
      const p = this.progress(entry, now);
      if (entry.to === 0 && p >= 1) {
        this.entries.delete(key);
        continue;
      }
      const alpha = p >= 1 ? entry.to : entry.from + (entry.to - entry.from) * easeOut(p);
      const entering = entry.from === 0 && entry.to === 1;
      shown.push({ item: entry.item, alpha, progress: entering && p < 1 ? easeOut(p) : 1 });
    }
    return shown;
  }
}
