import Plotly from "plotly.js-dist-min";
import { useEffect, useRef } from "react";

import { useTheme } from "@/providers/theme-provider";

type Obj = Record<string, unknown>;

export interface PlotlyChartProps {
  data: Obj[];
  layout?: Obj;
  height?: number;
}

const palettes = {
  // Scientific palette: navy / blue first, then teal, amber, violet for secondary series.
  dark: {
    font: "#9fb0c8",
    grid: "rgba(148, 163, 184, 0.12)",
    zero: "rgba(148, 163, 184, 0.30)",
    colorway: ["#60a5fa", "#93c5fd", "#2dd4bf", "#fbbf24", "#c4b5fd", "#f87171"],
  },
  light: {
    font: "#475569",
    grid: "rgba(15, 23, 42, 0.08)",
    zero: "rgba(15, 23, 42, 0.25)",
    colorway: ["#1e3a8a", "#2563eb", "#0d9488", "#d97706", "#7c3aed", "#dc2626"],
  },
};

type Palette = (typeof palettes)["dark"];

function axis(base: Obj | undefined, p: Palette): Obj {
  return {
    gridcolor: p.grid,
    zerolinecolor: p.zero,
    linecolor: p.grid,
    tickfont: { size: 11 },
    title: { font: { size: 12 } },
    ...base,
  };
}

const config: Obj = {
  displaylogo: false,
  responsive: true,
  displayModeBar: "hover", // zoom / pan toolbar only while the pointer is over the chart
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines", "hoverClosestCartesian", "hoverCompareCartesian"],
};

/** Space reserved above the plot area for the toolbar, so it never covers data or legends. */
const MODEBAR_SPACE = 30;

/**
 * Collision-free layout: legends placed at the top (where Plotly draws its zoom/pan toolbar)
 * are moved below the plot, anchored to the container's bottom edge so they cannot overlap
 * the x-axis title either; the top margin always leaves room for the toolbar.
 */
function arrange(layout: Obj): Obj {
  const margin = { l: 52, r: 16, t: MODEBAR_SPACE, b: 44, ...(layout.margin as Obj | undefined) };
  margin.t = Math.max(Number(margin.t), MODEBAR_SPACE);
  let legend = layout.legend as Obj | undefined;
  if (layout.showlegend) {
    const items = Number(layout.__legendItems ?? 2);
    const rows = Math.max(1, Math.ceil(items / 6));
    legend = {
      orientation: "h",
      ...legend,
      x: 0,
      xanchor: "left",
      y: 0,
      yanchor: "bottom",
      yref: "container",
      font: { size: 11 },
    };
    margin.b = Number(margin.b) + 22 * rows;
  }
  const { __legendItems: _drop, ...rest } = layout;
  void _drop;
  return { ...rest, margin, ...(legend ? { legend } : {}) };
}

/** Theme-aware Plotly chart. Load it through `Chart`, which lazy-loads Plotly. */
export default function PlotlyChart({ data, layout = {}, height = 320 }: PlotlyChartProps) {
  const ref = useRef<HTMLDivElement>(null);
  const { resolvedTheme } = useTheme();

  // Render / update
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const p = palettes[resolvedTheme];
    const themedLayout: Obj = {
      autosize: true,
      height,
      margin: { l: 52, r: 16, t: 16, b: 44 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: '"IBM Plex Sans", system-ui, sans-serif', color: p.font, size: 12 },
      colorway: p.colorway,
      hoverlabel: { font: { family: '"JetBrains Mono", monospace', size: 11 } },
      showlegend: false,
      modebar: {
        orientation: "h",
        bgcolor: resolvedTheme === "dark" ? "rgba(15,23,42,0.75)" : "rgba(255,255,255,0.85)",
        color: p.font,
        activecolor: resolvedTheme === "dark" ? "#93c5fd" : "#1e40af",
      },
      ...arrange({ ...layout, __legendItems: data.length }),
      xaxis: axis(layout.xaxis as Obj | undefined, p),
      yaxis: axis(layout.yaxis as Obj | undefined, p),
    };
    void Plotly.react(el, data, themedLayout, config);
  }, [data, layout, height, resolvedTheme]);

  // Resize with container; clean up on unmount
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      // Resize rejects if the plot hasn't been drawn yet; that's harmless.
      Promise.resolve(Plotly.Plots.resize(el)).catch(() => undefined);
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
