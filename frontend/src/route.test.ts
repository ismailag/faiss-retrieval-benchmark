import { describe, expect, it } from "vitest";
import { type Route, hashOf, routeOf } from "./route";

const ROUTES: Route[] = [
  { page: "data", dataset: null },
  { page: "data", dataset: "my-docs" },
  { page: "connect" },
  { page: "learn", topic: "points" },
  { page: "learn", topic: "public", dataset: null },
  { page: "learn", topic: "public", dataset: "glove-100-angular" },
  { page: "learn", topic: "benchmarks" },
];

describe("route", () => {
  it("comes back from its own address", () => {
    for (const route of ROUTES) expect(routeOf(hashOf(route))).toEqual(route);
  });

  it("opens the user's data for an empty or an unknown address", () => {
    for (const hash of ["", "#", "#/", "#/data", "#/nowhere", "#/data/a/b/c"]) {
      expect(routeOf(hash)).toEqual({ page: "data", dataset: null });
    }
  });

  it("opens the made-up points for an unknown topic", () => {
    expect(routeOf("#/learn")).toEqual({ page: "learn", topic: "points" });
    expect(routeOf("#/learn/other")).toEqual({ page: "learn", topic: "points" });
  });
});
