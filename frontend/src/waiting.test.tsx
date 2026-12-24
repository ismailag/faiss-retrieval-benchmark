import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { textOf } from "./playground/fixtures";
import { Skeleton, Waiting, elapsedText } from "./waiting";

describe("elapsedText", () => {
  it("counts seconds, then minutes, then hours", () => {
    expect(elapsedText(0)).toBe("0 s");
    expect(elapsedText(59_999)).toBe("59 s");
    expect(elapsedText(65_000)).toBe("1 min 05 s");
    expect(elapsedText(2 * 3_600_000 + 10 * 60_000)).toBe("2 h 10 min");
  });

  it("never shows a negative time", () => {
    expect(elapsedText(-5_000)).toBe("0 s");
  });
});

describe("Waiting", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-24T10:01:05Z"));
  });
  afterEach(() => vi.useRealTimers());

  it("says what it waits for and how long it has waited", () => {
    const since = Date.parse("2026-12-24T10:00:00Z");
    expect(textOf(renderToStaticMarkup(<Waiting since={since}>Searching</Waiting>))).toContain("Searching 1 min 05 s");
  });

  it("does not read the time to a screen reader every second", () => {
    expect(renderToStaticMarkup(<Waiting>Searching</Waiting>)).toMatch(/aria-hidden="true"[^>]*>0 s</);
  });
});

describe("Skeleton", () => {
  it("holds the place of the content and says that it is busy", () => {
    const html = renderToStaticMarkup(<Skeleton rows={4} message="Loading the texts" />);
    expect(html).toContain('aria-busy="true"');
    expect(html.match(/class="skeleton-line"/g)).toHaveLength(4);
    expect(textOf(html)).toContain("Loading the texts");
  });
});
