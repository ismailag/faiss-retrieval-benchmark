import type {
  CustomSeriesRenderItemAPI,
  CustomSeriesRenderItemParams,
  CustomSeriesRenderItemReturn,
} from "echarts";
import type { EChartsCoreOption } from "echarts/core";
import { useMemo } from "react";
import type { BenchmarkResult, IndexResult, Measured, SearchCase } from "../api";
import type { Palette } from "../theme";
import { useChart } from "../useChart";

const SHAPES = ["circle", "rect", "triangle", "diamond"] as const;

export function plain(value: number): string {
  if (value >= 100) return Math.round(value).toLocaleString("en-US");
  if (value >= 1) return value.toFixed(1);
  return value.toFixed(3);
}

function ranged(m: Measured, format: (v: number) => string = plain): string {
  return `${format(m.median)} (${format(m.min)}–${format(m.max)})`;
}

/** Thin lines from min to max on both axes. Data rows: [x, y, xMin, xMax, yMin, yMax]. */
function errorBars(data: number[][], color: string): object {
  return {
    type: "custom",
    silent: true,
    data,
    encode: { x: [0, 2, 3], y: [1, 4, 5] },
    z: 1,
    renderItem: (
      _params: CustomSeriesRenderItemParams,
      api: CustomSeriesRenderItemAPI,
    ): CustomSeriesRenderItemReturn => {
      const v = (i: number) => Number(api.value(i));
      const segment = (from: number[], to: number[]) => {
        const a = api.coord(from);
        const b = api.coord(to);
        return {
          type: "line" as const,
          shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] },
          style: { stroke: color, lineWidth: 1 },
        };
      };
      return {
        type: "group",
        children: [
          segment([v(2), v(1)], [v(3), v(1)]),
          segment([v(0), v(4)], [v(0), v(5)]),
        ],
      };
    },
  };
}

function axisStyle(palette: Palette) {
  return {
    nameTextStyle: { color: palette.ink2 },
    axisLine: { lineStyle: { color: palette.axis } },
    axisLabel: { color: palette.ink2 },
    splitLine: { lineStyle: { color: palette.grid } },
  };
}

function tooltip(palette: Palette) {
  return {
    trigger: "item",
    backgroundColor: palette.surface,
    borderColor: palette.axis,
    textStyle: { color: palette.ink },
  };
}

interface TradeoffPoint {
  value: [number, number];
  index: string;
  item: SearchCase;
}

/**
 * Recall against a speed metric for every index: one line per HNSW build (hue = M, marker =
 * efConstruction, as in the README charts), one point for exact search, min-max error bars.
 */
export function TradeoffChart({
  result,
  palette,
  metric,
  xName,
  format,
}: {
  result: BenchmarkResult;
  palette: Palette;
  metric: (c: SearchCase) => Measured;
  xName: string;
  format: (v: number) => string;
}) {
  const option = useMemo((): EChartsCoreOption => {
    const k = result.config.k;
    const hnsw = result.indexes.filter((i) => i.hnsw);
    const ms = [...new Set(hnsw.map((i) => i.hnsw?.m ?? 0))].sort((a, b) => a - b);
    const efcs = [...new Set(hnsw.map((i) => i.hnsw?.ef_construction ?? 0))].sort((a, b) => a - b);
    const series: object[] = [];
    for (const index of result.indexes) {
      const isFlat = !index.hnsw;
      const color = isFlat
        ? palette.ink
        : (palette.series[ms.indexOf(index.hnsw?.m ?? 0)] ?? palette.ink);
      const data: TradeoffPoint[] = index.searches.map((c) => ({
        value: [metric(c).median, c.recall_at_k.median],
        index: index.label,
        item: c,
      }));
      series.push(
        {
          name: index.label,
          type: isFlat ? "scatter" : "line",
          data,
          symbol: isFlat ? "diamond" : SHAPES[efcs.indexOf(index.hnsw?.ef_construction ?? 0)],
          symbolSize: 9,
          lineStyle: { width: 2, color },
          itemStyle: { color, borderColor: palette.surface, borderWidth: 1.5 },
          z: 3,
        },
        errorBars(
          index.searches.map((c) => {
            const x = metric(c);
            const r = c.recall_at_k;
            return [x.median, r.median, x.min, x.max, r.min, r.max];
          }),
          color,
        ),
      );
    }
    return {
      animation: false,
      backgroundColor: "transparent",
      grid: { left: 56, right: 24, top: 24, bottom: 76 },
      legend: {
        bottom: 0,
        textStyle: { color: palette.ink2 },
        data: result.indexes.map((i) => i.label),
      },
      tooltip: {
        ...tooltip(palette),
        formatter: (params: { data?: TradeoffPoint }) => {
          const d = params.data;
          if (!d?.item) return "";
          const c = d.item;
          const ef = c.ef_search === null ? "" : ` · efSearch ${c.ef_search}`;
          const dist = c.distance_computations_per_query;
          return [
            `<b>${d.index}</b>${ef}`,
            `recall@${k}: ${ranged(c.recall_at_k, (v) => v.toFixed(3))}`,
            `${xName}: ${ranged(metric(c), format)}`,
            `distances / query: ${dist ? ranged(dist) : `${result.config.dataset.n_base.toLocaleString("en-US")} (all)`}`,
          ].join("<br/>");
        },
      },
      xAxis: {
        type: "log",
        name: xName,
        nameLocation: "middle",
        nameGap: 28,
        ...axisStyle(palette),
        axisLabel: { color: palette.ink2, formatter: (v: number) => plain(v) },
      },
      yAxis: {
        type: "value",
        name: `recall@${k}`,
        max: 1,
        scale: true,
        ...axisStyle(palette),
      },
      series,
    };
  }, [result, palette, metric, xName, format]);

  const element = useChart(option);
  return <div ref={element} className="chart" role="img" aria-label={`recall against ${xName}`} />;
}

/** Horizontal bars per index with min-max error bars and the median at the bar end. */
export function BarsChart({
  result,
  palette,
  value,
  scale,
  xName,
  format,
  reference,
}: {
  result: BenchmarkResult;
  palette: Palette;
  value: (i: IndexResult) => Measured;
  scale: number;
  xName: string;
  format: (v: number) => string;
  reference?: { value: number; label: string };
}) {
  const option = useMemo((): EChartsCoreOption => {
    const labels = result.indexes.map((i) => i.label);
    const values = result.indexes.map((i) => value(i));
    return {
      animation: false,
      backgroundColor: "transparent",
      grid: { left: 150, right: 72, top: 16, bottom: 44 },
      tooltip: {
        ...tooltip(palette),
        formatter: (params: { dataIndex: number }) => {
          const m = values[params.dataIndex];
          const label = labels[params.dataIndex];
          if (!m || !label) return "";
          const s = (v: number) => format(v / scale);
          return `<b>${label}</b><br/>${xName}: ${s(m.median)} (${s(m.min)}–${s(m.max)})`;
        },
      },
      xAxis: { type: "value", name: xName, nameLocation: "middle", nameGap: 28, ...axisStyle(palette) },
      yAxis: {
        type: "category",
        data: labels,
        inverse: true,
        ...axisStyle(palette),
        splitLine: { show: false },
      },
      series: [
        {
          type: "bar",
          data: values.map((m) => m.median / scale),
          barWidth: "55%",
          itemStyle: { color: palette.series[0], borderRadius: [0, 4, 4, 0] },
          label: {
            show: true,
            position: "right",
            distance: 10,
            color: palette.ink,
            formatter: (p: { value: number }) => format(p.value),
          },
          markLine: reference
            ? {
                silent: true,
                symbol: "none",
                lineStyle: { color: palette.ink2, type: "solid", width: 1 },
                label: { color: palette.ink2, formatter: reference.label },
                data: [{ xAxis: reference.value }],
              }
            : undefined,
        },
        {
          type: "custom",
          silent: true,
          data: values.map((m, row) => [m.min / scale, m.max / scale, row]),
          encode: { x: [0, 1], y: 2 },
          renderItem: (
            _params: CustomSeriesRenderItemParams,
            api: CustomSeriesRenderItemAPI,
          ): CustomSeriesRenderItemReturn => {
            const a = api.coord([Number(api.value(0)), Number(api.value(2))]);
            const b = api.coord([Number(api.value(1)), Number(api.value(2))]);
            return {
              type: "line",
              shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] },
              style: { stroke: palette.ink, lineWidth: 1 },
            };
          },
          z: 3,
        },
      ],
    };
  }, [result, palette, value, scale, xName, format, reference]);

  const element = useChart(option);
  return <div ref={element} className="chart short" role="img" aria-label={xName} />;
}
