import { describe, expect, it } from "vitest";
import { Blend, Fader, NO_VALUE, Tween } from "./motion";

describe("Tween", () => {
  it("settles exactly on the target and then stops", () => {
    const tween = new Tween([0, 10], 200);
    tween.set([2, 20], 0, false);
    const [a, b] = tween.value(100);
    expect(a).toBeGreaterThan(0);
    expect(a).toBeLessThan(2);
    expect(b).toBeGreaterThan(10);
    expect(b).toBeLessThan(20);
    expect(tween.busy(199)).toBe(true);
    expect(tween.value(200)).toEqual([2, 20]);
    expect(tween.value(5000)).toEqual([2, 20]);
    expect(tween.busy(200)).toBe(false);
  });

  it("jumps to the target when asked to snap", () => {
    const tween = new Tween([0], 200);
    tween.set([5], 0, true);
    expect(tween.value(0)).toEqual([5]);
    expect(tween.busy(0)).toBe(false);
  });

  it("jumps to a new target that arrives while it still runs", () => {
    const tween = new Tween([0], 200);
    tween.set([2], 0, false);
    tween.set([4], 100, false);
    expect(tween.value(100)).toEqual([4]);
  });

  it("starts the next transition from where it settled", () => {
    const tween = new Tween([0], 200);
    tween.set([2], 0, false);
    tween.set([4], 300, false);
    expect(tween.value(300)).toEqual([2]);
    expect(tween.value(500)).toEqual([4]);
  });
});

interface Item {
  key: string;
  value: number;
}

const keys = (shown: { item: Item }[]) =>
  shown.map((s) => s.item.key).sort((a, b) => a.localeCompare(b));

describe("Fader", () => {
  it("fades a new item in to exactly 1", () => {
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }], 0, false);
    expect(fader.frame(0)[0]?.alpha).toBe(0);
    const middle = fader.frame(100)[0]?.alpha ?? 0;
    expect(middle).toBeGreaterThan(0);
    expect(middle).toBeLessThan(1);
    expect(fader.frame(200)[0]?.alpha).toBe(1);
    expect(fader.busy(200)).toBe(false);
  });

  it("fades a leaving item out and then removes it", () => {
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }, { key: "b", value: 2 }], 0, true);
    fader.set([{ key: "b", value: 2 }], 1000, false);
    const during = fader.frame(1100);
    expect(keys(during)).toEqual(["a", "b"]);
    const leaving = during.find((s) => s.item.key === "a");
    expect(leaving?.alpha).toBeGreaterThan(0);
    expect(leaving?.alpha).toBeLessThan(1);
    expect(keys(fader.frame(1200))).toEqual(["b"]);
  });

  it("shows only items of the old or the new set, with the new data of kept items", () => {
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }, { key: "b", value: 2 }], 0, true);
    fader.set([{ key: "b", value: 20 }, { key: "c", value: 3 }], 1000, false);
    const shown = fader.frame(1050);
    expect(keys(shown)).toEqual(["a", "b", "c"]);
    expect(shown.find((s) => s.item.key === "b")).toMatchObject({ alpha: 1, item: { value: 20 } });
  });

  it("fades an item in again when it comes back after it left", () => {
    // The caller stops asking for frames once nothing moves, so the finished fade-out is
    // never collected by frame() before the item returns.
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }], 0, true);
    fader.set([], 1000, false);
    fader.set([{ key: "a", value: 1 }], 2000, false);
    expect(fader.frame(2000)[0]?.alpha).toBe(0);
    expect(fader.frame(2200)).toEqual([{ item: { key: "a", value: 1 }, alpha: 1, progress: 1 }]);
  });

  it("applies the new set at once when asked to snap", () => {
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }], 0, true);
    fader.set([{ key: "b", value: 2 }], 1000, true);
    expect(fader.frame(1000)).toEqual([{ item: { key: "b", value: 2 }, alpha: 1, progress: 1 }]);
  });

  it("applies a new set at once while the last change still runs", () => {
    const fader = new Fader<Item>(200);
    fader.set([{ key: "a", value: 1 }], 0, false);
    fader.set([{ key: "b", value: 2 }], 50, false);
    expect(fader.frame(50)).toEqual([{ item: { key: "b", value: 2 }, alpha: 1, progress: 1 }]);
  });
});

describe("Blend", () => {
  /** What the shader shows: the mix of `from` and `to` at `now`. */
  const shown = (blend: Blend, now: number) =>
    [...blend.to].map((to, i) => {
      const from = blend.from[i] ?? Number.NaN;
      return from === NO_VALUE ? to : from + (to - from) * blend.progress(now);
    });

  it("eases every value to its target and then stops", () => {
    const blend = new Blend(2, 400);
    blend.set([0, 1], 0, true);
    blend.set([1, 0], 1000, false);
    expect(shown(blend, 1000)).toEqual([0, 1]);
    expect(shown(blend, 1100)[0]).toBeGreaterThan(0);
    expect(shown(blend, 1100)[0]).toBeLessThan(1);
    expect(blend.busy(1399)).toBe(true);
    expect(shown(blend, 1400)).toEqual([1, 0]);
    expect(blend.busy(1400)).toBe(false);
  });

  it("goes on from the values on screen when a new target arrives midway", () => {
    const blend = new Blend(1, 400);
    blend.set([0], 0, true);
    blend.set([1], 0, false);
    const [before] = shown(blend, 100);
    blend.set([0.2], 100, false);
    expect(shown(blend, 100)[0]).toBeCloseTo(before ?? Number.NaN);
    expect(shown(blend, 500)[0]).toBeCloseTo(0.2);
  });

  it("jumps to the target when asked to snap", () => {
    const blend = new Blend(1, 400);
    blend.set([0.75], 0, true);
    expect(shown(blend, 0)).toEqual([0.75]);
    expect(blend.busy(0)).toBe(false);
  });

  it("keeps a missing value apart from a score of 0", () => {
    const blend = new Blend(1, 400);
    expect([...blend.to]).toEqual([NO_VALUE]);
    blend.set([0], 0, false);
    expect([blend.from[0], blend.to[0]]).toEqual([NO_VALUE, 0]);
    blend.set([], 1000, false);
    expect(blend.to[0]).toBe(NO_VALUE);
  });
});
