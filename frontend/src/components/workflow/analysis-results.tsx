import { CircleAlert } from "lucide-react";

import { SignalCharts } from "@/components/charts/signal-charts";
import { Distribution, TopK } from "@/components/classification/prediction-results";
import { RunDownload } from "@/components/history/run-download";
import { ReliabilityCard } from "@/components/reliability/reliability-card";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import type { AnalysisResult } from "@/lib/analysis";
import { cn } from "@/lib/utils";

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

/** Results of one signal-analysis run, all values from the backend response. */
export function AnalysisResults({ result }: { result: AnalysisResult }) {
  const { prediction, reliability, signal, ground_truth: truth } = result;
  return (
    <section id="analysis-results" className="space-y-5 scroll-mt-20">
      <div className="flex flex-wrap items-end justify-between gap-3 border-b pb-3">
        <div>
          <p className="eyebrow">Results · RUN-{String(result.run_id).padStart(6, "0")} · model #{result.model.id}</p>
          <h2 className="text-lg font-semibold tracking-tight">Analysis results</h2>
        </div>
        <RunDownload runId={result.run_id} />
      </div>

      <Card>
        <CardContent className="grid gap-4 p-5 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="eyebrow">Predicted modulation</p>
            <p className="font-mono text-3xl font-semibold tracking-tight text-primary">{prediction.predicted_class}</p>
          </div>
          <div>
            <p className="eyebrow">Confidence</p>
            <p className="font-mono text-2xl font-semibold">{pct(reliability.calibrated_confidence ?? prediction.confidence)}</p>
            <p className="text-[11px] text-muted-foreground">
              {reliability.calibrated ? `calibrated · raw ${pct(prediction.confidence)}` : "raw softmax (not calibrated)"}
            </p>
          </div>
          <div>
            <p className="eyebrow">Reliability</p>
            <p className={cn("text-lg font-semibold capitalize",
              reliability.level === "high" && "text-success", reliability.level === "moderate" && "text-warning",
              reliability.level === "low" && "text-destructive", reliability.level === "unavailable" && "text-muted-foreground")}>
              {reliability.level === "unavailable" ? "Not assessed" : reliability.level}
            </p>
          </div>
          <div>
            <p className="eyebrow">Signal</p>
            <p className="font-mono text-sm">
              {signal.source === "upload" ? signal.filename : `dataset frame #${signal.index}`}
            </p>
            <p className="text-[11px] text-muted-foreground">
              {signal.n_samples} samples · SNR {signal.snr_db === null ? "unknown (not in upload format)" : `${signal.snr_db} dB`}
            </p>
            {truth && (
              <Badge variant={truth.correct ? "success" : "destructive"} className="mt-1">
                true {truth.true_class} · {truth.correct ? "correct" : "incorrect"}
              </Badge>
            )}
          </div>
        </CardContent>
      </Card>

      {result.notes.length > 0 && (
        <div className="space-y-1 rounded-md border bg-muted/60 px-4 py-2.5">
          {result.notes.map((n) => (
            <p key={n} className="flex items-start gap-2 text-xs text-muted-foreground">
              <CircleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {n}
            </p>
          ))}
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-2">
          <ReliabilityCard reliability={reliability} predicted={prediction.predicted_class} />
          <TopK prediction={prediction} />
        </div>
        <div className="lg:col-span-3">
          <Distribution
            prediction={prediction}
            trueClass={truth?.true_class}
            calibrated={reliability.calibrated_probabilities}
            temperature={reliability.temperature}
          />
        </div>
      </div>
      <SignalCharts analysis={result.analysis} />
    </section>
  );
}
