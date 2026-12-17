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

// Same shapes as the README charts: one per HNSW efConstruction and per IVF nlist value, a
// diamond for exact search. The IVF shapes are a triangle and an upside-down triangle.
const HNSW_SHAPES = ["circle", "rect"] as const;
const IVF_SHAPES = ["triangle", "path://M0,0L10,0L5,10Z"] as const;

export function plain(value: number): string {
  if (value >= 100) return Math.round(value).toLocaleString("en-US");
  if (value >= 1) return value.toFixed(1);
  return value.toFixed(3);
}

function ranged(m: Measured, format: (v: number) => string = plain): string {
  return `${format(m.median)} (${format(m.min)}–${format(m.max)})`;
}

/** The search parameter of one case: "efSearch 64", "nprobe 8", or a dash for exact search. */
export function setting(c: SearchCase): string {
  if (c.ef_search !== null) return `efSearch ${c.ef_search}`;
  if (c.nprobe !== null) return `nprobe ${c.nprobe}`;
  return "–";
}

/**
 * Thin lines from min to max on both axes. Data rows: [x, y, xMin, xMax, yMin, yMax].
 * `name` is the name of the series the bars belong to: the legend shows and hides every series
 * of one name together, so hiding an index also hides its bars.
 */
function errorBars(data: number[][], color: string, name: string): object {
  return {
    name,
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
 * efConstruction) and per IVF build (last hue, dashed, marker = nlist), as in the README
 * charts; one point for exact search; min-max error bars.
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
    const slots = result.dataset.n_queries * k;
    const sorted = (values: number[]) => [...new Set(values)].sort((a, b) => a - b);
    const ms = sorted(result.indexes.flatMap((i) => (i.hnsw ? [i.hnsw.m] : [])));
    const efcs = sorted(result.indexes.flatMap((i) => (i.hnsw ? [i.hnsw.ef_construction] : [])));
    const nlists = sorted(result.indexes.flatMap((i) => (i.ivf ? [i.ivf.nlist] : [])));
    // The last validated hue is reserved for IVF, so it keeps its color in every chart.
    const ivfColor = palette.series[palette.series.length - 1] ?? palette.ink;
    const look = (index: IndexResult) => {
      if (index.hnsw) {
        return {
          color: palette.series[ms.indexOf(index.hnsw.m)] ?? palette.ink,
          symbol: HNSW_SHAPES[efcs.indexOf(index.hnsw.ef_construction)] ?? "circle",
          dashed: false,
        };
      }
      if (index.ivf) {
        const symbol = IVF_SHAPES[nlists.indexOf(index.ivf.nlist)] ?? "triangle";
        return { color: ivfColor, symbol, dashed: true };
      }
      return { color: palette.ink, symbol: "diamond", dashed: false };
    };
    const series: object[] = [];
    for (const index of result.indexes) {
      const { color, symbol, dashed } = look(index);
      const data: TradeoffPoint[] = index.searches.map((c) => ({
        value: [metric(c).median, c.recall_at_k.median],
        index: index.label,
        item: c,
      }));
      series.push(
        {
          name: index.label,
          type: index.kind === "flat" ? "scatter" : "line",
          data,
          symbol,
          symbolSize: 9,
          lineStyle: { width: 2, color, type: dashed ? "dashed" : "solid" },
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
          index.label,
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
          const search = setting(c);
          const dist = c.distance_computations_per_query;
          const lines = [
            `<b>${d.index}</b>${search === "–" ? "" : ` · ${search}`}`,
            `recall@${k}: ${ranged(c.recall_at_k, (v) => v.toFixed(3))}`,
            `${xName}: ${ranged(metric(c), format)}`,
            `distances / query: ${dist ? ranged(dist) : `${result.dataset.n_base.toLocaleString("en-US")} (all)`}`,
          ];
          if (c.missing_ids.max > 0) {
            lines.push(
              `empty result slots: ${ranged(c.missing_ids)} of ${slots.toLocaleString("en-US")}, counted as misses`,
            );
          }
          return lines.join("<br/>");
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
  detail,
}: {
  result: BenchmarkResult;
  palette: Palette;
  value: (i: IndexResult) => Measured;
  scale: number;
  xName: string;
  format: (v: number) => string;
  reference?: { value: number; label: string };
  /** An extra tooltip line for one index. */
  detail?: (i: IndexResult) => string;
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
          const index = result.indexes[params.dataIndex];
          if (!m || !index) return "";
          const s = (v: number) => format(v / scale);
          const extra = detail ? `<br/>${detail(index)}` : "";
          return `<b>${index.label}</b><br/>${xName}: ${s(m.median)} (${s(m.min)}–${s(m.max)})${extra}`;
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
  }, [result, palette, value, scale, xName, format, reference, detail]);

  const element = useChart(option);
  return <div ref={element} className="chart short" role="img" aria-label={xName} />;
}
