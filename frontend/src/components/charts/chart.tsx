import { lazy, Suspense } from "react";

import { Skeleton } from "@/components/ui/skeleton";
import type { PlotlyChartProps } from "./plotly-chart";

const PlotlyChart = lazy(() => import("./plotly-chart"));

export type ChartProps = PlotlyChartProps;

export function Chart(props: ChartProps) {
  const height = props.height ?? 320;
  return (
    <Suspense fallback={<Skeleton className="w-full" style={{ height }} />}>
      <PlotlyChart {...props} />
    </Suspense>
  );
}
