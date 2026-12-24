import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoredDataset } from "../api";
import { DOCS, NO_JOBS, textOf } from "../playground/fixtures";
import { ModelSetup, checkModel, hostOf } from "./ModelSetup";

const UNKNOWN: StoredDataset = { ...DOCS, question_model: null };
const setup = (dataset: StoredDataset, onClose?: () => void) =>
  renderToStaticMarkup(<ModelSetup dataset={dataset} jobs={NO_JOBS} taken={["docs"]} onClose={onClose} />);

describe("ModelSetup", () => {
  it("starts with BGE-M3 for vectors of its size, and says that the texts stay here", () => {
    const shown = textOf(setup(UNKNOWN));
    expect(shown).toContain("Check BGE-M3");
    expect(shown).toContain("your texts stay here");
  });

  it("starts with the user's own model for vectors of another size, and says where the texts go", () => {
    const html = setup({ ...UNKNOWN, dim: 384 });
    const shown = textOf(html);
    expect(shown).toContain("Address of the model");
    expect(shown).toContain("Up to 20 of your texts now, and every question later, go to the address of your model");
    expect(shown).not.toContain("stay here");
    expect(html).toMatch(/type="password"/);
    // Nothing to check before the address and the name are there.
    expect(html).toMatch(/<button[^>]*disabled[^>]*>Check this model</);
  });

  it("can be closed only when a model is in use", () => {
    expect(setup(DOCS, () => {})).toContain("Keep the model in use");
    expect(setup(UNKNOWN)).not.toContain("Keep the model in use");
  });
});

describe("checkModel", () => {
  it("names no address for BGE-M3 on this computer", () => {
    expect(checkModel("docs")).toEqual({ kind: "check_model", dataset: "docs" });
  });

  it("keeps the space at the end of a prefix, and leaves out what was not given", () => {
    const own = { url: " https://llm.example/v1 ", model: "m", key: "", textPrefix: "", questionPrefix: "query: " };
    expect(JSON.parse(JSON.stringify(checkModel("docs", own)))).toEqual({
      kind: "check_model",
      dataset: "docs",
      url: "https://llm.example/v1",
      model: "m",
      question_prefix: "query: ",
    });
  });
});

describe("hostOf", () => {
  it("names the host the texts go to", () => {
    expect(hostOf("https://llm.example:8443/v1")).toBe("llm.example:8443");
    expect(hostOf("llm")).toBe("the address of your model");
    expect(hostOf("")).toBe("the address of your model");
  });
});
