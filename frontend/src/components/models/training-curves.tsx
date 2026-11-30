import { TrendingDown, TrendingUp } from "lucide-react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";

/** Train vs validation accuracy and loss per epoch, from the recorded Keras history. */
export function TrainingCurves({ history, bestEpoch }: { history: Record<string, number[]>; bestEpoch?: number | null }) {
  const epochs = (history.loss ?? []).map((_, i) => i + 1);
  const marker = bestEpoch
    ? [{ type: "line", x0: bestEpoch, x1: bestEpoch, yref: "paper", y0: 0, y1: 1, line: { dash: "dot", width: 1, color: "#94a3b8" } }]
    : [];
  const common = {
    showlegend: true,
    legend: { orientation: "h", x: 0, y: 1.14 },
    margin: { l: 52, r: 16, t: 28, b: 44 },
    shapes: marker,
  };
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <ChartCard title="Training accuracy" description="Per epoch; dotted line = best checkpoint" icon={TrendingUp}>
        <Chart
          height={300}
          data={[
            { type: "scatter", mode: "lines+markers", name: "train", x: epochs, y: history.accuracy ?? [], marker: { size: 4 } },
            { type: "scatter", mode: "lines+markers", name: "validation", x: epochs, y: history.val_accuracy ?? [], marker: { size: 4 } },
          ]}
          layout={{ ...common, xaxis: { title: { text: "Epoch" } }, yaxis: { title: { text: "Accuracy" }, rangemode: "tozero" } }}
        />
      </ChartCard>
      <ChartCard title="Training loss" description="Sparse categorical cross-entropy (+ L2)" icon={TrendingDown}>
        <Chart
          height={300}
          data={[
            { type: "scatter", mode: "lines+markers", name: "train", x: epochs, y: history.loss ?? [], marker: { size: 4 } },
            { type: "scatter", mode: "lines+markers", name: "validation", x: epochs, y: history.val_loss ?? [], marker: { size: 4 } },
          ]}
          layout={{ ...common, xaxis: { title: { text: "Epoch" } }, yaxis: { title: { text: "Loss" } } }}
        />
      </ChartCard>
    </div>
  );
}
