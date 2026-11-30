import { BarChart3, Crosshair, Gauge, Grid3x3, Layers, Sigma, Target, TrendingUp } from "lucide-react";
import { useState } from "react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { StatCard } from "@/components/common/stat-card";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { EvaluationRun } from "@/types/api";

const pct = (v: number) => `${(v * 100).toFixed(2)}%`;

/** Test-split evaluation of a trained model; every number comes from the stored evaluation run. */
export function EvaluationView({ evaluation }: { evaluation: EvaluationRun }) {
  const m = evaluation.metrics;
  const [normalized, setNormalized] = useState(true);
  const cm = m.confusion_matrix;
  const cmShown = normalized
    ? cm.map((row) => {
        const s = row.reduce((a, b) => a + b, 0);
        return row.map((v) => (s ? v / s : 0));
      })
    : cm;

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <StatCard label="Accuracy" icon={Target} value={pct(m.accuracy)} hint={`${m.num_samples.toLocaleString()} test frames`} />
        <StatCard label="Macro precision" icon={Crosshair} value={pct(m.macro.precision)} hint="Unweighted class mean" />
        <StatCard label="Macro recall" icon={Gauge} value={pct(m.macro.recall)} hint="Unweighted class mean" />
        <StatCard label="Macro F1" icon={Sigma} value={pct(m.macro.f1)} hint="Unweighted class mean" />
        <StatCard label="Top-3 accuracy" icon={Layers} value={pct(m.top3_accuracy)} hint="True class in top 3" />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard
          title="Confusion matrix"
          description="Rows = true class, columns = predicted class (test split)"
          icon={Grid3x3}
          badge={
            <Button variant="outline" size="sm" onClick={() => setNormalized((n) => !n)}>
              {normalized ? "Show counts" : "Row-normalise"}
            </Button>
          }
        >
          <Chart
            height={420}
            data={[
              {
                type: "heatmap",
                x: m.classes,
                y: m.classes,
                z: cmShown,
                colorscale: "Viridis",
                zmin: 0,
                colorbar: { thickness: 10, outlinewidth: 0 },
                hovertemplate: normalized
                  ? "true %{y} → pred %{x}<br>%{z:.1%}<extra></extra>"
                  : "true %{y} → pred %{x}<br>%{z} frames<extra></extra>",
              },
            ]}
            layout={{
              margin: { l: 72, r: 8, t: 16, b: 72 },
              xaxis: { title: { text: "Predicted" }, type: "category", tickangle: -45 },
              yaxis: { title: { text: "True" }, type: "category", autorange: "reversed" },
            }}
          />
        </ChartCard>

        <ChartCard title="SNR vs accuracy" description="Test accuracy at each SNR level" icon={TrendingUp}>
          <Chart
            height={420}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                x: m.snr_accuracy.map((s) => s.snr_db),
                y: m.snr_accuracy.map((s) => s.accuracy),
                text: m.snr_accuracy.map((s) => `${s.n} frames`),
                hovertemplate: "%{x} dB: %{y:.1%}<br>%{text}<extra></extra>",
                line: { width: 2 },
              },
            ]}
            layout={{
              xaxis: { title: { text: "SNR (dB)" } },
              yaxis: { title: { text: "Accuracy" }, range: [0, 1.02], tickformat: ".0%" },
            }}
          />
        </ChartCard>
      </div>

      <ChartCard title="Modulation-wise performance" description="Precision, recall and F1 per class (test split)" icon={BarChart3}>
        <Chart
          height={340}
          data={(["precision", "recall", "f1"] as const).map((k) => ({
            type: "bar",
            name: k === "f1" ? "F1" : k[0].toUpperCase() + k.slice(1),
            x: m.per_class.map((c) => c.class),
            y: m.per_class.map((c) => c[k]),
          }))}
          layout={{
            barmode: "group",
            showlegend: true,
            legend: { orientation: "h", x: 0, y: 1.12 },
            margin: { l: 52, r: 16, t: 28, b: 56 },
            xaxis: { type: "category" },
            yaxis: { range: [0, 1], tickformat: ".0%" },
          }}
        />
      </ChartCard>

      <ChartCard title="Per-class accuracy by SNR" description="Recall of each class at each SNR level" icon={Grid3x3}>
        <Chart
          height={360}
          data={[
            {
              type: "heatmap",
              x: m.snr_values_db,
              y: m.classes,
              z: m.class_snr_accuracy,
              zmin: 0,
              zmax: 1,
              colorscale: "Viridis",
              colorbar: { thickness: 10, outlinewidth: 0, tickformat: ".0%" },
              hovertemplate: "%{y} @ %{x} dB: %{z:.1%}<extra></extra>",
            },
          ]}
          layout={{ margin: { l: 72, r: 8, t: 16, b: 44 }, xaxis: { title: { text: "SNR (dB)" } }, yaxis: { type: "category" } }}
        />
      </ChartCard>

      <Card>
        <CardHeader>
          <CardTitle>Classification report</CardTitle>
          <CardDescription>scikit-learn report on the test split</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Class</TableHead>
                <TableHead className="text-right">Precision</TableHead>
                <TableHead className="text-right">Recall</TableHead>
                <TableHead className="text-right">F1</TableHead>
                <TableHead className="text-right">Support</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {m.per_class.map((c) => (
                <TableRow key={c.class}>
                  <TableCell className="font-mono text-xs">{c.class}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{c.precision.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{c.recall.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{c.f1.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{c.support}</TableCell>
                </TableRow>
              ))}
              {(
                [
                  ["macro avg", m.macro],
                  ["weighted avg", m.weighted],
                ] as const
              ).map(([name, v]) => (
                <TableRow key={name} className="bg-muted/30 font-medium">
                  <TableCell className="text-xs">{name}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{v.precision.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{v.recall.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{v.f1.toFixed(4)}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{m.num_samples}</TableCell>
                </TableRow>
              ))}
              <TableRow className="bg-muted/30 font-medium">
                <TableCell className="text-xs">accuracy</TableCell>
                <TableCell colSpan={2} />
                <TableCell className="text-right font-mono text-xs">{m.accuracy.toFixed(4)}</TableCell>
                <TableCell className="text-right font-mono text-xs">{m.num_samples}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
