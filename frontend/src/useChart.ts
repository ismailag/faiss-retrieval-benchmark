import { BarChart, CustomChart, LineChart, ScatterChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
} from "echarts/components";
import { type ECharts, type EChartsCoreOption, init, use } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { type RefObject, useEffect, useRef } from "react";

use([
  BarChart,
  CustomChart,
  LineChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);

/** Resize `chart` whenever `element` changes size; returns a function that stops it. */
function resizeWith(element: HTMLElement, chart: ECharts): () => void {
  const observer = new ResizeObserver(() => chart.resize());
  observer.observe(element);
  return () => observer.disconnect();
}

/**
 * Mount an ECharts instance on the returned element, keep it in sync with `option`, resize
 * it with its container, and dispose of it on unmount.
 */
export function useChart(option: EChartsCoreOption): RefObject<HTMLDivElement | null> {
  const element = useRef<HTMLDivElement | null>(null);
  const chart = useRef<ECharts | null>(null);

  useEffect(() => {
    if (!element.current) return;
    const instance = init(element.current, undefined, { renderer: "canvas" });
    chart.current = instance;
    const stopResizing = resizeWith(element.current, instance);
    return () => {
      stopResizing();
      instance.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    // Merge, but replace all series: components such as the legend keep their state (the
    // series a reader hid) while the data updates.
    // Chart text in the page's typeface: the --font stack of styles/base.css.
    const font = getComputedStyle(document.documentElement).getPropertyValue("--font").trim();
    chart.current?.setOption(
      font ? { textStyle: { fontFamily: font }, ...option } : option,
      { replaceMerge: ["series"] },
    );
  }, [option]);

  return element;
}
