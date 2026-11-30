import { Activity, BarChart3, Grid3x3, Sigma, Target, Thermometer, TrendingUp } from "lucide-react";
import { useState } from "react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { StatCard } from "@/components/common/stat-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/utils";
import type { CalibrationReport, CalibrationRun } from "@/types/api";

const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);
const num = (v: number | null | undefined, d = 4) => (v === null || v === undefined ? "—" : v.toFixed(d));
const centers = (edges: number[]) => edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);

function Toggle<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div className="flex rounded-md border p-0.5">
      {options.map(([v, label]) => (
        <Button key={v} type="button" size="sm" variant={value === v ? "secondary" : "ghost"} className="h-6 px-2 text-[11px]" onClick={() => onChange(v)}>
          {label}
        </Button>
      ))}
    </div>
  );
}

function diagramTraces(report: CalibrationReport, name: string, color: string) {
  const bins = report.bins.filter((b) => b.count > 0);
  return {
    type: "scatter",
    mode: "lines+markers",
    name: `${name} (ECE ${pct(report.ece, 2)})`,
    x: bins.map((b) => b.mean_confidence),
    y: bins.map((b) => b.accuracy),
    text: bins.map((b) => `${b.count} frames`),
    hovertemplate: "conf %{x:.3f}<br>acc %{y:.3f}<br>%{text}<extra></extra>",
    marker: { size: 7, color },
    line: { color, width: 2 },
  };
}

export function CalibrationResults({ run }: { run: CalibrationRun }) {
  const m = run.metrics;
  const a = m.analysis;
  const th = run.thresholds;
  const [split, setSplit] = useState<"test" | "val">("test");
  const [confKind, setConfKind] = useState<"calibrated_confidence" | "raw_confidence">("calibrated_confidence");
  const rep = m[split];
  const tb = m.test.before;
  const ta = m.test.after;
  const snr = a.by_snr.map((s) => s.snr_db);
  const levelColors = { high: "#34d399", moderate: "#f5a524", low: "#f43f5e" };
  const legend = { showlegend: true, legend: { orientation: "h", x: 0, y: 1.15 }, margin: { l: 52, r: 16, t: 32, b: 48 } };

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Temperature T"
          icon={Thermometer}
          value={run.temperature.toFixed(3)}
          tone={m.temperature_at_bound ? "warning" : "default"}
          hint={
            m.temperature_at_bound
              ? "Hit the search limit: the model's outputs carry little class information (check training)"
              : run.temperature > 1
                ? "> 1: raw outputs were over-confident"
                : run.temperature < 1
                  ? "< 1: raw outputs were under-confident"
                  : "≈ 1"
          }
        />
        <StatCard label="Test ECE" icon={Target} value={`${pct(tb.ece, 2)} → ${pct(ta.ece, 2)}`} hint="Before → after calibration" tone={ta.ece <= tb.ece ? "success" : "warning"} />
        <StatCard label="Test Brier score" icon={Sigma} value={`${num(tb.brier, 3)} → ${num(ta.brier, 3)}`} hint="Lower is better (0 – 2)" />
        <StatCard label="Test accuracy" icon={Activity} value={pct(ta.accuracy, 2)} hint="Unchanged by temperature scaling" />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Before vs after calibration</CardTitle>
            <CardDescription>Validation = data the temperature was fitted on; test = held out</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Metric</TableHead>
                  <TableHead className="text-right">Val before</TableHead>
                  <TableHead className="text-right">Val after</TableHead>
                  <TableHead className="text-right">Test before</TableHead>
                  <TableHead className="text-right">Test after</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {(
                  [
                    ["ECE", "ece", (v: number) => pct(v, 2)],
                    ["MCE", "mce", (v: number) => pct(v, 2)],
                    ["Brier", "brier", (v: number) => num(v)],
                    ["NLL", "nll", (v: number) => num(v)],
                    ["Mean confidence", "mean_confidence", (v: number) => pct(v, 2)],
                    ["Accuracy", "accuracy", (v: number) => pct(v, 2)],
                  ] as const
                ).map(([label, key, f]) => (
                  <TableRow key={key}>
                    <TableCell className="text-xs">{label}</TableCell>
                    {[m.val.before, m.val.after, m.test.before, m.test.after].map((r, i) => (
                      <TableCell key={i} className="text-right font-mono text-xs">
                        {f(r[key])}
                      </TableCell>
                    ))}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <p className="mt-3 text-[11px] text-muted-foreground">
              Confidence (what the model claims) and accuracy (how often it is right) differ before calibration; ECE
              measures that gap. Temperature scaling changes confidence but never which class is predicted.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Reliability levels on the test split</CardTitle>
            <CardDescription>Thresholds {th.selected_on}; accuracy here is measured, not assumed</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-3 gap-3">
              {(["high", "moderate", "low"] as const).map((lv) => (
                <div key={lv} className="rounded-lg border bg-muted/20 p-3 text-center">
                  <p className="text-[11px] font-medium uppercase tracking-wider" style={{ color: levelColors[lv] }}>
                    {lv}
                  </p>
                  <p className="font-mono text-lg">{pct(a.by_level[lv].fraction)}</p>
                  <p className="text-[11px] text-muted-foreground">of predictions</p>
                  <p className="mt-1 font-mono text-xs">acc {pct(a.by_level[lv].accuracy)}</p>
                </div>
              ))}
            </div>
            <dl className="space-y-1.5 text-xs">
              {(["high", "moderate"] as const).map((lv) => (
                <div key={lv} className="flex flex-wrap justify-between gap-2 border-b pb-1.5">
                  <dt className="capitalize text-muted-foreground">{lv} threshold (target {pct(th[lv].target_accuracy, 0)})</dt>
                  <dd className="font-mono">
                    {th[lv].attainable ? (
                      <>
                        conf ≥ {th[lv].threshold.toFixed(3)} · val acc {pct(th[lv].val_accuracy)} · coverage {pct(th[lv].val_coverage)}
                      </>
                    ) : (
                      <Badge variant="warning">target not attainable on validation</Badge>
                    )}
                  </dd>
                </div>
              ))}
              <div className="flex justify-between">
                <dt className="text-muted-foreground">High also needs margin ≥ / Low if entropy ≥</dt>
                <dd className="font-mono">
                  {th.margin_high} / {th.entropy_low}
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard
          title="Reliability diagram"
          description="Accuracy vs confidence per bin; diagonal = perfect calibration"
          icon={Target}
          badge={<Toggle value={split} options={[["test", "Test"], ["val", "Val"]]} onChange={setSplit} />}
        >
          <Chart
            height={360}
            data={[
              { type: "scatter", mode: "lines", name: "perfect", x: [0, 1], y: [0, 1], hoverinfo: "skip", line: { dash: "dash", width: 1, color: "#94a3b8" } },
              diagramTraces(rep.before, "before", "#f5a524"),
              diagramTraces(rep.after, "after", "#2563eb"),
            ]}
            layout={{ ...legend, xaxis: { title: { text: "Confidence" }, range: [0, 1] }, yaxis: { title: { text: "Accuracy" }, range: [0, 1] } }}
          />
        </ChartCard>

        <ChartCard
          title="Confidence histogram"
          description="Correct vs incorrect test predictions"
          icon={BarChart3}
          badge={
            <Toggle
              value={confKind}
              options={[["calibrated_confidence", "Calibrated"], ["raw_confidence", "Raw"]]}
              onChange={setConfKind}
            />
          }
        >
          <Chart
            height={360}
            data={(["correct", "incorrect"] as const).map((k) => ({
              type: "bar",
              name: k,
              x: centers(a.histograms.edges),
              y: a.histograms[confKind][k],
              marker: { color: k === "correct" ? "#34d399" : "#f43f5e", opacity: 0.75 },
            }))}
            layout={{ ...legend, barmode: "overlay", bargap: 0.05, xaxis: { title: { text: "Confidence" }, range: [0, 1] }, yaxis: { title: { text: "Frames" } } }}
          />
        </ChartCard>

        <ChartCard title="SNR vs confidence" description="Mean confidence per SNR, with measured accuracy for reference" icon={TrendingUp}>
          <Chart
            height={340}
            data={[
              { type: "scatter", mode: "lines+markers", name: "raw confidence", x: snr, y: a.by_snr.map((s) => s.mean_raw_confidence), line: { color: "#f5a524" } },
              { type: "scatter", mode: "lines+markers", name: "calibrated confidence", x: snr, y: a.by_snr.map((s) => s.mean_calibrated_confidence), line: { color: "#2563eb" } },
              { type: "scatter", mode: "lines", name: "accuracy", x: snr, y: a.by_snr.map((s) => s.accuracy), line: { dash: "dot", color: "#94a3b8" } },
            ]}
            layout={{ ...legend, xaxis: { title: { text: "SNR (dB)" } }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }}
          />
        </ChartCard>

        <ChartCard title="SNR vs accuracy" description="Overall and per reliability level; bars = share of Low predictions" icon={Activity}>
          <Chart
            height={340}
            data={[
              { type: "bar", name: "uncertain (Low) share", x: snr, y: a.by_snr.map((s) => s.uncertain_fraction), marker: { color: "rgba(244,63,94,0.25)" } },
              { type: "scatter", mode: "lines+markers", name: "overall", x: snr, y: a.by_snr.map((s) => s.accuracy), line: { color: "#64748b", width: 2.5 } },
              ...(["high", "moderate", "low"] as const).map((lv) => ({
                type: "scatter",
                mode: "lines+markers",
                name: lv,
                x: snr,
                y: a.by_snr.map((s) => s.levels[lv].accuracy),
                line: { color: levelColors[lv], width: 1.5 },
                marker: { size: 4 },
                connectgaps: false,
              })),
            ]}
            layout={{ ...legend, xaxis: { title: { text: "SNR (dB)" } }, yaxis: { range: [0, 1.02], tickformat: ".0%" } }}
          />
        </ChartCard>
      </div>

      <ChartCard title="Modulation-wise reliability" description="Per true class on the test split" icon={Grid3x3}>
        <Chart
          height={340}
          data={[
            { type: "bar", name: "accuracy", x: a.by_class.map((c) => c.class), y: a.by_class.map((c) => c.accuracy), marker: { color: "#94a3b8" } },
            { type: "bar", name: "mean calibrated confidence", x: a.by_class.map((c) => c.class), y: a.by_class.map((c) => c.mean_calibrated_confidence), marker: { color: "#2563eb" } },
            { type: "bar", name: "uncertain (Low) share", x: a.by_class.map((c) => c.class), y: a.by_class.map((c) => c.uncertain_fraction), marker: { color: "#f43f5e" } },
          ]}
          layout={{ ...legend, barmode: "group", xaxis: { type: "category" }, yaxis: { range: [0, 1], tickformat: ".0%" } }}
        />
      </ChartCard>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard title="Uncertainty distribution" description="Normalised predictive entropy, correct vs incorrect" icon={Sigma}>
          <Chart
            height={320}
            data={(["correct", "incorrect"] as const).map((k) => ({
              type: "bar",
              name: k,
              x: centers(a.histograms.edges),
              y: a.histograms.entropy[k],
              marker: { color: k === "correct" ? "#34d399" : "#f43f5e", opacity: 0.75 },
            }))}
            layout={{ ...legend, barmode: "overlay", bargap: 0.05, xaxis: { title: { text: "Normalised entropy" }, range: [0, 1] }, yaxis: { title: { text: "Frames" } } }}
          />
        </ChartCard>

        {m.mc_dropout ? (
          <ChartCard
            title="MC-dropout mutual information"
            description={`${m.mc_dropout.passes} passes on ${m.mc_dropout.n} test frames: epistemic uncertainty`}
            icon={Sigma}
          >
            <Chart
              height={320}
              data={(["correct", "incorrect"] as const).map((k) => ({
                type: "bar",
                name: k,
                x: centers(m.mc_dropout!.mutual_information_histogram.edges),
                y: m.mc_dropout!.mutual_information_histogram[k],
                marker: { color: k === "correct" ? "#34d399" : "#f43f5e", opacity: 0.75 },
              }))}
              layout={{ ...legend, barmode: "overlay", bargap: 0.05, xaxis: { title: { text: "Mutual information (nats)" } }, yaxis: { title: { text: "Frames" } } }}
            />
          </ChartCard>
        ) : (
          <Card className="flex items-center justify-center p-6 text-center text-xs text-muted-foreground">
            Monte-Carlo dropout analysis was not run for this calibration (MC passes = 0).
          </Card>
        )}
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Correct vs incorrect predictions</CardTitle>
          <CardDescription>Uncertainty is only useful if it is higher when the model is wrong</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Group</TableHead>
                <TableHead className="text-right">Frames</TableHead>
                <TableHead className="text-right">Raw conf.</TableHead>
                <TableHead className="text-right">Calibrated conf.</TableHead>
                <TableHead className="text-right">Norm. entropy</TableHead>
                <TableHead className="text-right">Top-2 margin</TableHead>
                {m.mc_dropout && <TableHead className="text-right">MC mutual info</TableHead>}
              </TableRow>
            </TableHeader>
            <TableBody>
              {(["correct", "incorrect"] as const).map((k) => {
                const g = a.correct_vs_incorrect[k];
                return (
                  <TableRow key={k}>
                    <TableCell className={cn("text-xs font-medium", k === "correct" ? "text-success" : "text-destructive")}>{k}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{g.n.toLocaleString()}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(g.mean_raw_confidence)}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(g.mean_calibrated_confidence)}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{num(g.mean_entropy, 3)}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(g.mean_margin)}</TableCell>
                    {m.mc_dropout && (
                      <TableCell className="text-right font-mono text-xs">{num(m.mc_dropout.mean_mutual_information[k], 4)}</TableCell>
                    )}
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
