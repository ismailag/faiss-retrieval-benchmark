import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Inspector } from "./Inspector";
import { START_SETTINGS, selectedRow } from "./ProjectionMode";
import { neighborStrength } from "./engine";
import type { Passage } from "../../api";
import type { Group, Neighbor } from "./scores";

const NEIGHBORS: Neighbor[] = [
  { id: 5, group: "preserved", spaceRank: 1, mapRank: 2, similarity: 0.91 },
  { id: 6, group: "displaced", spaceRank: 2, mapRank: 1_204, similarity: 0.8 },
  { id: 9, group: "false", spaceRank: 2_311, mapRank: 1, similarity: 0.12 },
];

function inspector(
  neighbors: Neighbor[] | undefined,
  hidden: Group[] = [],
  error?: string,
  passage: Passage | null = null,
  idOf: (dot: number) => number = (dot) => dot,
): string {
  const html = renderToStaticMarkup(
    <Inspector
      row={17}
      idOf={idOf}
      k={2}
      recall={0.5}
      datasetDim={100}
      passage={passage}
      neighbors={neighbors}
      error={error}
      hidden={new Set(hidden)}
      onToggle={() => {}}
      onSelect={() => {}}
      onSearch={() => {}}
    />,
  );
  return html;
}
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

describe("inspector", () => {
  it("gives the vector's own recall and the size of each group", () => {
    const shown = text(inspector(NEIGHBORS));
    expect(shown).toContain("id 17");
    expect(shown).toContain("50% recall@2 · keeps 1 of 2");
    expect(shown).toContain("Preserved 1 near in 100-D and on the map");
    expect(shown).toContain("Displaced 1 near in 100-D, drawn farther away");
    expect(shown).toContain("False 1 near on the map, farther in 100-D");
  });

  it("offers a search from the vector: on the projection, a click only inspects it", () => {
    expect(inspector(NEIGHBORS)).toMatch(/<button[^>]*>Search from this dot</);
  });

  it("gives each neighbor its true rank before its map rank", () => {
    const shown = text(inspector(NEIGHBORS));
    expect(shown).toContain("6 2 1,204 0.80");
    expect(shown).toContain("9 2,311 1 0.12");
  });

  it("names each vector by its dataset row, as a search result does", () => {
    const html = inspector(NEIGHBORS, [], undefined, null, (dot) => dot + 40_000);
    expect(html).toContain('aria-label="Vector 40017"');
    const shown = text(html);
    expect(shown).toContain("id 40017");
    expect(shown).toContain("40006 2 1,204 0.80");
  });

  it("folds a hidden group but keeps its size", () => {
    const shown = text(inspector(NEIGHBORS, ["displaced"]));
    expect(shown).toContain("Displaced 1");
    expect(shown).not.toContain("1,204");
  });

  it("shows the vector's source id and whole text, as text and not as markup", () => {
    const html = inspector(NEIGHBORS, [], undefined, { id: "a-7", text: "Line <b>one</b>\nline two" });
    expect(html).toContain("source id a-7");
    expect(html).toContain("Line &lt;b&gt;one&lt;/b&gt;\nline two");
  });

  it("says when the source had no text for the vector", () => {
    expect(inspector(NEIGHBORS, [], undefined, { id: 7, text: null })).toContain("no text in the source");
    expect(inspector(NEIGHBORS, [], undefined, { id: 7, text: "" })).toContain("no text in the source");
  });

  it("shows no text block for a dataset stored without text", () => {
    expect(inspector(NEIGHBORS)).not.toContain("source id");
    expect(inspector(NEIGHBORS)).not.toContain("inspector-excerpt");
  });

  it("puts each neighbor's excerpt under its row and skips the empty ones", () => {
    const [first, second, third] = NEIGHBORS;
    if (!first || !second || !third) throw new Error("missing neighbor");
    const html = inspector([{ ...first, excerpt: "about cats" }, { ...second, excerpt: null }, third]);
    expect(text(html)).toContain("5 1 2 0.91 about cats");
    expect(html.match(/inspector-excerpt/g)).toHaveLength(1);
  });

  it("says that the neighbors are loading, or why they are missing", () => {
    expect(inspector(undefined)).toContain("Loading the neighbors");
    expect(inspector(undefined, [], "timeout")).toContain("could not be loaded: timeout");
  });
});

describe("the selected vector", () => {
  it("belongs to one map only", () => {
    const settings = { ...START_SETTINGS, selected: { map: "glove:2:7", row: 17 } };
    expect(selectedRow(settings, "glove:2:7")).toBe(17);
    expect(selectedRow(settings, "glove:2:8")).toBeNull();
    expect(selectedRow(START_SETTINGS, "glove:2:7")).toBeNull();
  });

  it("draws many neighbors fainter than few", () => {
    expect(neighborStrength(200).line).toBeLessThan(neighborStrength(50).line);
    expect(neighborStrength(50).line).toBeLessThan(neighborStrength(10).line);
    expect(neighborStrength(1)).toEqual(neighborStrength(10));
    expect(neighborStrength(200).mark).toBeGreaterThan(0.3);
    expect(neighborStrength(200).size).toBeLessThan(1);
  });
});
