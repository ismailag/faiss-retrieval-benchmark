import type { ECharts, EChartsCoreOption } from "echarts/core";
import { useMemo, useRef } from "react";
import type { PointsResponse, SearchResponse } from "../api";
import type { Palette } from "../theme";
import { useChart } from "../useChart";

type Point = [number, number];

/** The first two coordinates of an API point, which can carry more. */
export function toPoint(p: number[]): Point {
  return [p[0] ?? Number.NaN, p[1] ?? Number.NaN];
}

export interface Extent {
  min: number;
  max: number;
}

/** A square extent around all points, so both axes share one scale and circles stay round. */
export function squareExtent(points: Point[]): Extent {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const half = (Math.max(x1 - x0, y1 - y0) / 2) * 1.08;
  const center = (x0 + x1 + y0 + y1) / 4;
  return { min: center - half, max: center + half };
}

/** The visible window of a plot, in data coordinates. Both axes always span the same length. */
export interface View {
  x: [number, number];
  y: [number, number];
}

/** A square window of `halfWidth` around `center`. */
export function viewAround(center: Point, halfWidth: number): View {
  return {
    x: [center[0] - halfWidth, center[0] + halfWidth],
    y: [center[1] - halfWidth, center[1] + halfWidth],
  };
}

const DRAG_TOLERANCE_PX = 4;

interface Marker {
  value: Point;
  id: number;
  rank: number;
  distance: number;
  status: string;
}

/** An IVF cell center; `scanned` is its rank among the scanned cells (1 = nearest), or 0. */
interface Center {
  value: Point;
  cell: number;
  scanned: number;
}

const PLUS = "path://M-1,-9H1V-1H9V1H1V9H-1V1H-9V-1H-1Z";

export function ordinal(n: number): string {
  const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${suffix}`;
}

function circle(center: Point, radius: number): Point[] {
  return Array.from({ length: 73 }, (_, i) => {
    const angle = (i / 72) * 2 * Math.PI;
    return [center[0] + radius * Math.cos(angle), center[1] + radius * Math.sin(angle)];
  });
}

export function NeighborPlot({
  mode,
  points,
  result,
  extent,
  view,
  palette,
  onPick,
  onView,
}: {
  mode: "exact" | "approx";
  points: PointsResponse;
  result: SearchResponse | undefined;
  extent: Extent;
  view: View | undefined;
  palette: Palette;
  onPick: (query: Point) => void;
  onView: (view: View) => void;
}) {
  const pick = useRef(onPick);
  pick.current = onPick;
  const reportView = useRef(onView);
  reportView.current = onView;
  const fullExtent = useRef(extent);
  fullExtent.current = extent;

  const option = useMemo((): EChartsCoreOption => {
    const xy = points.points.map(toPoint);
    const at = (id: number): Point => xy[id] ?? [Number.NaN, Number.NaN];
    const markers = (
      ids: number[],
      list: { ids: number[]; distances: number[] },
      status: string,
    ): Marker[] =>
      ids.map((id) => {
        const rank = list.ids.indexOf(id);
        return { value: at(id), id, rank: rank + 1, distance: list.distances[rank] ?? Number.NaN, status };
      });

    const window = view ?? { x: [extent.min, extent.max], y: [extent.min, extent.max] };
    const span = window.x[1] - window.x[0];
    // More decimals as the view narrows, so tick labels stay distinct when zoomed in.
    const decimals = Math.min(6, Math.max(1, Math.ceil(-Math.log10(span / 5))));
    // Points grow a little with zoom, so neighbors inside the radius stand apart.
    const zoom = (extent.max - extent.min) / span;
    const pointSize = Math.min(7, 3 + Math.log2(Math.max(1, zoom)));
    const axis = {
      type: "value",
      min: extent.min,
      max: extent.max,
      axisLine: { lineStyle: { color: palette.axis } },
      axisLabel: { color: palette.ink2, formatter: (v: number) => v.toFixed(decimals) },
      splitLine: { lineStyle: { color: palette.grid } },
    };
    const ring = (color: string) => ({
      color: "transparent",
      borderColor: color,
      borderWidth: 2,
    });

    // IVF: the points of the scanned cells are drawn darker, the others stay faint.
    const cells = mode === "approx" ? result?.ivf : undefined;
    const scannedCells = new Set(cells?.searched_cells ?? []);
    const inScannedCell = (_: Point, i: number) => scannedCells.has(cells?.cell_of_point[i] ?? -1);
    const pointSeries = (name: string, data: Point[], color: string) => ({
      name,
      type: "scatter",
      data,
      symbolSize: pointSize,
      large: true,
      largeThreshold: 2000,
      silent: true,
      itemStyle: { color, opacity: 0.55 },
      z: 1,
    });
    const searchedCells = cells?.searched_cells ?? [];
    const centers: Center[] =
      cells?.centroids.map((value, cell) => ({
        value: toPoint(value),
        cell,
        scanned: searchedCells.indexOf(cell) + 1,
      })) ?? [];
    const centerSeries = (name: string, data: Center[], fill: string) => ({
      name,
      type: "scatter",
      symbol: "rect",
      symbolSize: 8,
      data,
      itemStyle: { color: fill, borderColor: palette.centroid, borderWidth: 1.5 },
      z: 2,
    });
    const series: object[] = cells
      ? [
          pointSeries(
            "points",
            xy.filter((p, i) => !inScannedCell(p, i)),
            palette.vector,
          ),
          pointSeries("scanned cells", xy.filter(inScannedCell), palette.vectorScanned),
          // Hollow squares: every cell center. Filled on top: the centers of the scanned cells.
          centerSeries("cell center", centers, "transparent"),
          centerSeries(
            "scanned cell center",
            centers.filter((c) => c.scanned > 0),
            palette.centroid,
          ),
        ]
      : [pointSeries("points", xy, palette.vector)];
    if (result) {
      const radius = result.exact.distances[result.exact.distances.length - 1] ?? 0;
      series.push({
        name: `distance of the k-th true neighbor`,
        type: "line",
        data: circle(toPoint(result.query), radius),
        showSymbol: false,
        silent: true,
        lineStyle: { color: palette.sphere, width: 1, opacity: 0.8 },
        z: 2,
      });
      if (mode === "exact") {
        series.push({
          name: "true neighbor",
          type: "scatter",
          data: markers(result.exact.ids, result.exact, "true neighbor"),
          symbolSize: 9,
          itemStyle: { color: palette.correct, borderColor: palette.surface, borderWidth: 1.5 },
          z: 3,
        });
      } else {
        series.push(
          {
            name: "correct",
            type: "scatter",
            data: markers(result.matched_ids, result.approx, "correct"),
            symbolSize: 9,
            itemStyle: { color: palette.correct, borderColor: palette.surface, borderWidth: 1.5 },
            z: 4,
          },
          {
            name: "approx-only",
            type: "scatter",
            symbol: "diamond",
            data: markers(result.incorrect_ids, result.approx, "approx-only: not a true neighbor"),
            symbolSize: 11,
            itemStyle: { color: palette.approxOnly, borderColor: palette.surface, borderWidth: 1.5 },
            z: 4,
          },
          {
            name: "missed",
            type: "scatter",
            data: markers(result.missed_ids, result.exact, "missed: true neighbor not returned"),
            symbolSize: 12,
            itemStyle: ring(palette.missed),
            z: 3,
          },
        );
      }
      series.push({
        name: "query",
        type: "scatter",
        symbol: PLUS,
        data: [toPoint(result.query)],
        symbolSize: 16,
        silent: true,
        itemStyle: { color: palette.query },
        z: 5,
      });
    }

    const legendNames =
      mode === "exact"
        ? ["true neighbor", "query"]
        : ["correct", "approx-only", "missed", "query", ...(cells ? ["scanned cells", "cell center"] : [])];
    return {
      animation: false,
      backgroundColor: "transparent",
      grid: { left: 44, right: 16, top: 16, bottom: 44 },
      xAxis: axis,
      yAxis: axis,
      dataZoom: [
        {
          type: "inside",
          xAxisIndex: 0,
          filterMode: "none",
          startValue: window.x[0],
          endValue: window.x[1],
        },
        {
          type: "inside",
          yAxisIndex: 0,
          filterMode: "none",
          startValue: window.y[0],
          endValue: window.y[1],
        },
      ],
      legend: {
        data: legendNames,
        bottom: 0,
        textStyle: { color: palette.ink2 },
        itemWidth: 12,
        itemHeight: 12,
      },
      tooltip: {
        trigger: "item",
        backgroundColor: palette.surface,
        borderColor: palette.axis,
        textStyle: { color: palette.ink },
        formatter: (params: { data?: Partial<Marker & Center> }) => {
          const d = params.data;
          if (d?.cell !== undefined) {
            const scanned = d.scanned ? `scanned, ${ordinal(d.scanned)} nearest to the query` : "not scanned";
            return `cell ${d.cell} center<br/>${scanned}`;
          }
          if (!d || d.id === undefined) return "";
          const rank = d.rank && d.rank > 0 ? ` · rank ${d.rank}` : "";
          return `id ${d.id}${rank}<br/>distance ${d.distance?.toFixed(4)}<br/>${d.status}`;
        },
      },
      series,
    };
  }, [mode, points, result, extent, view, palette]);

  const element = useChart(option, (chart: ECharts) => {
    let pressedAt: [number, number] = [0, 0];
    chart.getZr().on("mousedown", (event) => {
      pressedAt = [event.offsetX, event.offsetY];
    });
    chart.on("datazoom", () => {
      const zooms = chart.getOption().dataZoom as { start?: number; end?: number }[] | undefined;
      const [zx, zy] = zooms ?? [];
      if (!zx || !zy) return;
      const { min, max } = fullExtent.current;
      const at = (percent: number | undefined, fallback: number) =>
        min + ((max - min) * (percent ?? fallback)) / 100;
      reportView.current({
        x: [at(zx.start, 0), at(zx.end, 100)],
        y: [at(zy.start, 0), at(zy.end, 100)],
      });
    });
    chart.getZr().on("click", (event) => {
      // A drag pans the view; only a click without movement picks a new query.
      const moved = Math.hypot(event.offsetX - pressedAt[0], event.offsetY - pressedAt[1]);
      if (moved > DRAG_TOLERANCE_PX) return;
      const pixel = [event.offsetX, event.offsetY];
      if (!chart.containPixel({ gridIndex: 0 }, pixel)) return;
      const value = chart.convertFromPixel({ gridIndex: 0 }, pixel) as number[];
      const [x, y] = value;
      if (x !== undefined && y !== undefined) pick.current([x, y]);
    });
  });

  return <div ref={element} className="plot" role="img" aria-label={`${mode} search plot`} />;
}
