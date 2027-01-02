import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { textOf } from "../playground/fixtures";
import { RelevancePart, relevanceLine } from "./RelevancePart";
import type { RelevanceState } from "./useRelevance";

const OFF: RelevanceState = {
  status: {
    provider: "Cloudflare Workers AI",
    model: "@cf/baai/bge-reranker-base",
    host: "api.cloudflare.com",
    ready: true,
  },
  ready: true,
  on: false,
  turn: () => {},
  unasked: false,
  giveAccount: () => Promise.resolve(),
  ratings: undefined,
  nSent: 0,
  retry: () => {},
  order: "cosine",
  setOrder: () => {},
  colored: false,
  setColored: () => {},
  open: true,
  setOpen: () => {},
};
const COMPLETE = { relevance: new Map([[1, 0.9], [2, 0.1], [3, null]]), complete: true };
const FAILED = { relevance: new Map(), complete: false, error: "refused the request (401)" };

const part = (more: Partial<RelevanceState> = {}) =>
  renderToStaticMarkup(<RelevancePart relevance={{ ...OFF, ...more }} onShowMap={() => {}} />);

describe("relevanceLine", () => {
  const line = (more: Partial<RelevanceState>) => relevanceLine({ ...OFF, ...more });

  it("says if it is on, and how many of the chunks were sent", () => {
    expect(line({})).toBe("Off");
    expect(line({ on: true })).toBe("On");
    expect(line({ on: true, ratings: COMPLETE, nSent: 2 })).toBe("On · 2 of 3 chunks sent");
    expect(line({ on: true, ratings: COMPLETE, nSent: 0 })).toBe("On · 0 of 3 chunks sent");
  });

  it("gives no number of an older answer while new chunks are rated", () => {
    expect(line({ on: true, ratings: { ...COMPLETE, complete: false }, nSent: 2 })).toBe("On");
  });

  it("says when there is no answer", () => {
    expect(line({ on: true, ratings: FAILED, nSent: 2 })).toBe("No answer");
  });
});

describe("RelevancePart", () => {
  it("says what leaves this computer, where it goes and when, before the click", () => {
    const html = part();
    const says = textOf(html);
    expect(html).toContain("<strong>Your question and the found chunks go to Cloudflare Workers AI</strong> (api.cloudflare.com)");
    expect(says).toContain("with every question, and again for new chunks when you change a setting.");
    expect(says.indexOf("go to Cloudflare")).toBeLessThan(says.indexOf("Turn on"));
  });

  it("says what the model does and what it cannot do, before the click", () => {
    const says = textOf(part());
    expect(says).toContain("The model bge-reranker-base predicts how relevant each chunk is, from 0 to 1.");
    expect(says).toContain("made for English and Chinese");
    expect(says).toContain("reads only the start of a long chunk");
  });

  it("explains the numbers while it is on, but never over the form, whose button must stay in sight", () => {
    const says = textOf(part({ on: true }));
    expect(says).toContain("a prediction, not the truth");
    expect(says).toContain("It changes no search result.");
    expect(says).toContain("From 0.50 on, this page calls a chunk relevant: a choice, not a measured limit.");
    for (const without of [part(), part({ ready: false }), part({ on: true, ratings: FAILED })]) {
      expect(textOf(without)).not.toContain("From 0.50 on");
    }
  });

  it("is one click away when the server knows an account", () => {
    const html = part();
    expect(html).toMatch(/<button type="button" class="button">Turn on</);
    expect(html).not.toContain("<input");
  });

  it("asks for the account first when there is none, and never shows the token", () => {
    const html = part({ ready: false });
    expect(textOf(html)).toMatch(/Cloudflare account ID .*API token/);
    expect(html.match(/type="password"/g)).toHaveLength(1);
    expect(textOf(html)).toContain("Workers AI - Read and Workers AI - Edit");
    expect(textOf(html)).toContain("forgets both when it restarts");
    expect(html).toMatch(/<button type="submit" class="button" disabled="">Turn on</);
    expect(html.match(/<button/g)).toHaveLength(1);
  });

  it("can always be turned off while it is on", () => {
    expect(textOf(part({ on: true, ratings: COMPLETE }))).toContain("Turn off");
    expect(textOf(part({ on: true, ratings: FAILED }))).toContain("Turn off");
    expect(textOf(part())).not.toContain("Turn off");
  });

  it("says what it waits for when it is on without a typed question", () => {
    expect(textOf(part({ on: true, unasked: true }))).toContain("It starts with your next question.");
    // The search for a question still runs: it has started.
    expect(textOf(part({ on: true }))).not.toContain("It starts with");
    expect(textOf(part({ unasked: true }))).not.toContain("It starts with");
  });

  it("can color the map, once there is a question to rate the chunks for", () => {
    const button = /aria-pressed="(true|false)"[^>]*>Color the map by relevance</;
    expect(part({ on: true }).match(button)?.[1]).toBe("false");
    expect(part({ on: true, colored: true }).match(button)?.[1]).toBe("true");
    for (const useless of [part(), part({ on: true, unasked: true })]) {
      expect(useless).not.toContain("Color the map");
    }
  });

  it("takes another account after an error, and only then", () => {
    const failed = part({ on: true, ratings: FAILED });
    expect(failed).toContain('type="password"');
    expect(textOf(failed)).toContain("Use this account");
    expect(part({ on: true, ratings: COMPLETE })).not.toContain('type="password"');
  });

  it("opens and closes with its state, so the list can open it", () => {
    expect(part({ open: true })).toMatch(/^<details class="more" open="">/);
    expect(part({ open: false })).toMatch(/^<details class="more">/);
  });

  it("offers nothing before the server said where the chunks go", () => {
    const html = part({ status: undefined, ready: false });
    expect(html).not.toContain("<button");
    expect(html).toContain("skeleton");
  });
});
