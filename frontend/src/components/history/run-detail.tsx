import { X } from "lucide-react";

import { Chart } from "@/components/charts/chart";
import { EmptyState } from "@/components/common/empty-state";
import { levelStyle } from "@/components/reliability/reliability-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn, formatDate } from "@/lib/utils";
import { RunDownload } from "./run-download";

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(2)}%`);

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b py-1.5 last:border-0">
      <dt className="text-xs text-muted-foreground">{k}</dt>
      <dd className="break-all text-right font-mono text-xs">{v}</dd>
    </div>
  );
}

/** Full stored details of one run, with its own download buttons. */
export function RunDetailPanel({ runId, onClose }: { runId: number; onClose: () => void }) {
  const run = useApi(() => api.getRun(runId), { key: runId });
  const r = run.data;

  return (
    <Card className="border-primary/30">
      <CardHeader className="flex-row items-start justify-between gap-3 space-y-0">
        <div className="space-y-1">
          <CardTitle>{r ? r.run_label : `Run ${runId}`}</CardTitle>
          <CardDescription>{r?.timestamp ? formatDate(r.timestamp) : "Stored run details"}</CardDescription>
        </div>
        <div className="flex items-center gap-2">
          <RunDownload runId={runId} />
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close details">
            <X />
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        {run.loading && !r ? (
          <Skeleton className="h-64 w-full" />
        ) : run.error ? (
          <EmptyState icon={X} title="Run not available" description={run.error.message} />
        ) : r ? (
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-2xl font-semibold text-primary">{r.prediction.predicted_class}</span>
                <span className={cn("rounded-md border px-2 py-0.5 text-xs font-medium", levelStyle[r.reliability.level].cls)}>
                  {levelStyle[r.reliability.level].label}
                </span>
                {r.ground_truth && (
                  <Badge variant={r.ground_truth.correct ? "success" : "destructive"}>
                    true {r.ground_truth.true_class}
                  </Badge>
                )}
              </div>
              {r.reliability.warning && <p className="text-xs text-muted-foreground">{r.reliability.warning}</p>}
              <dl>
                <Row k="Raw confidence" v={pct(r.prediction.raw_confidence)} />
                <Row k="Calibrated confidence" v={pct(r.prediction.calibrated_confidence)} />
                <Row k="Normalised entropy" v={r.uncertainty.entropy_normalized.toFixed(4)} />
                <Row k="Top-2 margin" v={pct(r.uncertainty.top2_margin)} />
                <Row
                  k="MC dropout"
                  v={r.uncertainty.mc_dropout ? `${r.uncertainty.mc_dropout.passes} passes · MI ${r.uncertainty.mc_dropout.mutual_information.toFixed(4)}` : "not used"}
                />
                <Row k="Top-3" v={r.prediction.top3.map((t) => `${t.class} ${pct(t.probability)}`).join(" · ")} />
                <Row
                  k="Input"
                  v={
                    r.input.source === "dataset"
                      ? `dataset #${String(r.input.dataset_id)} frame #${r.input.sample_index}${r.input.split_subset ? ` (${String(r.input.split_subset)})` : ""}`
                      : `${r.input.filename} · ${String(r.input.layout ?? "")}`
                  }
                />
                <Row k="Samples" v={`${r.input.n_samples ?? "—"}${r.input.n_windows && Number(r.input.n_windows) > 1 ? ` · ${String(r.input.n_windows)} windows` : ""}`} />
                <Row k="SNR" v={r.input.snr_db === null ? "unknown (upload)" : `${r.input.snr_db} dB`} />
                <Row k="Model" v={`#${r.model.id ?? "deleted"} ${r.model.name}`} />
                <Row k="Model test accuracy (stored)" v={pct(r.model.stored_test_evaluation?.test_accuracy ?? null)} />
                <Row k="Calibration" v={r.reliability.calibrated ? `#${r.reliability.calibration_id} · T = ${r.reliability.temperature?.toFixed(3)}` : "not calibrated"} />
              </dl>
            </div>
            {r.prediction.probabilities ? (
              <Chart
                height={320}
                data={[
                  {
                    type: "bar",
                    name: "raw",
                    x: r.prediction.probabilities.map((p) => p.class),
                    y: r.prediction.probabilities.map((p) => p.probability),
                  },
                  ...(r.prediction.calibrated_probabilities
                    ? [{
                        type: "bar",
                        name: "calibrated",
                        x: r.prediction.probabilities.map((p) => p.class),
                        y: r.prediction.calibrated_probabilities,
                      }]
                    : []),
                ]}
                layout={{
                  barmode: "group",
                  showlegend: !!r.prediction.calibrated_probabilities,
                  legend: { orientation: "h", x: 0, y: 1.12 },
                  xaxis: { type: "category", tickangle: -30 },
                  yaxis: { range: [0, 1], tickformat: ".0%" },
                }}
              />
            ) : (
              <EmptyState
                icon={X}
                title="Full distribution not stored"
                description="This run was recorded before full probability storage existed; only the top-3 is available."
              />
            )}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}
