import { BarChart3, CircleCheck, CircleX, Info, Trophy, TriangleAlert } from "lucide-react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { RunDownload } from "@/components/history/run-download";
import { ReliabilityCard } from "@/components/reliability/reliability-card";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { useTheme } from "@/providers/theme-provider";
import type { Prediction, SamplePrediction, UploadPrediction } from "@/types/api";

const pct = (v: number) => `${(v * 100).toFixed(2)}%`;

export function TopK({ prediction }: { prediction: Prediction }) {
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-sm">
          <Trophy className="h-4 w-4 text-primary" /> Top-3 predictions
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {prediction.top_k.map((t) => (
          <div key={t.class} className="space-y-1">
            <div className="flex items-baseline justify-between text-sm">
              <span className="flex items-center gap-2">
                <span className="font-mono text-xs text-muted-foreground">#{t.rank}</span>
                <span className={cn("font-mono font-medium", t.rank === 1 && "text-primary")}>{t.class}</span>
              </span>
              <span className="font-mono text-xs">{pct(t.probability)}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-muted">
              <div
                className={cn("h-full rounded-full", t.rank === 1 ? "bg-primary" : "bg-primary/40")}
                style={{ width: `${Math.max(t.probability * 100, 0.5)}%` }}
              />
            </div>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

export function Distribution({
  prediction,
  trueClass,
  calibrated,
  temperature,
}: {
  prediction: Prediction;
  trueClass?: string;
  calibrated?: number[] | null;
  temperature?: number | null;
}) {
  const { resolvedTheme } = useTheme();
  const primary = resolvedTheme === "dark" ? "#2563eb" : "#1e40af";
  const muted = resolvedTheme === "dark" ? "rgba(148,163,184,0.35)" : "rgba(100,116,139,0.35)";
  const ok = resolvedTheme === "dark" ? "#34d399" : "#059669";
  const classes = prediction.probabilities.map((p) => p.class);
  const traces: Record<string, unknown>[] = [
    {
      type: "bar",
      name: "raw softmax",
      x: classes,
      y: prediction.probabilities.map((p) => p.probability),
      marker: {
        color: classes.map((c) => (c === prediction.predicted_class ? primary : muted)),
        line: { width: classes.map((c) => (c === trueClass ? 2.5 : 0)), color: ok },
      },
      hovertemplate: "%{x}: %{y:.4%} (raw)<extra></extra>",
    },
  ];
  if (calibrated) {
    traces.push({
      type: "bar",
      name: `calibrated (T = ${temperature?.toFixed(3)})`,
      x: classes,
      y: calibrated,
      marker: { color: "#f5a524", opacity: 0.8 },
      hovertemplate: "%{x}: %{y:.4%} (calibrated)<extra></extra>",
    });
  }
  return (
    <ChartCard
      title="Probability distribution"
      description={`All ${classes.length} classes${calibrated ? ", raw vs calibrated" : ""}${trueClass ? " · green outline = true class" : ""}`}
      icon={BarChart3}
    >
      <Chart
        height={300}
        data={traces}
        layout={{
          barmode: "group",
          showlegend: !!calibrated,
          legend: { orientation: "h", x: 0, y: 1.14 },
          margin: { l: 52, r: 16, t: calibrated ? 28 : 16, b: 56 },
          xaxis: { type: "category", tickangle: -30 },
          yaxis: { range: [0, 1], tickformat: ".0%", title: { text: "Probability" } },
        }}
      />
    </ChartCard>
  );
}

function Headline({
  prediction,
  runId,
  children,
}: {
  prediction: Prediction;
  runId?: number | null;
  children?: React.ReactNode;
}) {
  return (
    <Card className="relative overflow-hidden">
      <CardContent className="relative space-y-3 p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
            Predicted modulation{runId ? ` · RUN-${String(runId).padStart(6, "0")}` : ""}
          </p>
          {runId ? <RunDownload runId={runId} /> : null}
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <p className="font-mono text-4xl font-semibold tracking-tight text-primary">{prediction.predicted_class}</p>
          <p className="pb-1 font-mono text-lg">{pct(prediction.confidence)}</p>
        </div>
        {children}
      </CardContent>
    </Card>
  );
}

export function SampleResult({ result }: { result: SamplePrediction }) {
  return (
    <div className="space-y-6">
      <Headline prediction={result.prediction} runId={result.history_id}>
        <div className="flex flex-wrap items-center gap-2 text-sm">
          {result.correct ? (
            <Badge variant="success">
              <CircleCheck className="h-3 w-3" /> correct
            </Badge>
          ) : (
            <Badge variant="destructive">
              <CircleX className="h-3 w-3" /> incorrect
            </Badge>
          )}
          <span className="text-muted-foreground">
            true class <span className="font-mono text-foreground">{result.true_class}</span> · {result.snr_db} dB SNR · frame #
            {result.index}
            {result.split_subset && ` · ${result.split_subset} split`}
          </span>
        </div>
        {result.warning && (
          <p className="flex items-start gap-2 text-xs text-warning">
            <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {result.warning}
          </p>
        )}
      </Headline>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-6 lg:col-span-2">
          <ReliabilityCard reliability={result.reliability} predicted={result.prediction.predicted_class} />
          <TopK prediction={result.prediction} />
        </div>
        <div className="lg:col-span-3">
          <Distribution
            prediction={result.prediction}
            trueClass={result.true_class}
            calibrated={result.reliability.calibrated_probabilities}
            temperature={result.reliability.temperature}
          />
        </div>
      </div>
    </div>
  );
}

export function UploadResult({ result }: { result: UploadPrediction }) {
  return (
    <div className="space-y-6">
      <Headline prediction={result.prediction} runId={result.history_id}>
        <p className="text-sm text-muted-foreground">
          <span className="font-mono text-foreground">{result.filename}</span> · {result.layout} · {result.n_samples} samples ·{" "}
          {result.n_windows} window{result.n_windows > 1 ? "s" : ""}
          {result.aggregation && ` · ${result.aggregation}`}
        </p>
        <ul className="space-y-1">
          {result.notes.map((n) => (
            <li key={n} className="flex items-start gap-2 text-xs text-muted-foreground">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" /> {n}
            </li>
          ))}
        </ul>
      </Headline>
      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-6 lg:col-span-2">
          <ReliabilityCard reliability={result.reliability} predicted={result.prediction.predicted_class} />
          <TopK prediction={result.prediction} />
          {result.windows.length > 1 && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm">Per-window predictions</CardTitle>
              </CardHeader>
              <CardContent className="max-h-64 space-y-1 overflow-y-auto scrollbar-thin font-mono text-xs">
                {result.windows.map((w) => (
                  <div key={w.window} className="flex justify-between border-b py-1 last:border-0">
                    <span className="text-muted-foreground">
                      #{w.window} @ {w.start_sample}
                    </span>
                    <span>
                      {w.predicted_class} · {pct(w.confidence)}
                    </span>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </div>
        <div className="lg:col-span-3">
          <Distribution
            prediction={result.prediction}
            calibrated={result.reliability.calibrated_probabilities}
            temperature={result.reliability.temperature}
          />
        </div>
      </div>
    </div>
  );
}
