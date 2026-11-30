import { Info, ShieldAlert, ShieldCheck, ShieldQuestion, TriangleAlert } from "lucide-react";
import { Link } from "react-router-dom";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { Reliability, ReliabilityLevel } from "@/types/api";

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

export const levelStyle: Record<ReliabilityLevel, { label: string; cls: string; icon: typeof ShieldCheck }> = {
  high: { label: "High reliability", cls: "text-success bg-success/10 border-success/30", icon: ShieldCheck },
  moderate: { label: "Moderate reliability", cls: "text-warning bg-warning/10 border-warning/30", icon: ShieldQuestion },
  low: { label: "Low reliability", cls: "text-destructive bg-destructive/10 border-destructive/30", icon: ShieldAlert },
  unavailable: { label: "Reliability not assessed", cls: "text-muted-foreground bg-muted/40 border-border", icon: Info },
};

function Meter({ label, value, marks, hint }: { label: string; value: number | null; marks?: number[]; hint?: string }) {
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono">{pct(value)}</span>
      </div>
      <div className="relative h-2 overflow-hidden rounded-full bg-muted">
        {value !== null && <div className="h-full rounded-full bg-primary" style={{ width: `${Math.min(value, 1) * 100}%` }} />}
        {marks?.filter((m) => m <= 1).map((m) => (
          <span key={m} className="absolute top-0 h-full w-px bg-foreground/60" style={{ left: `${m * 100}%` }} />
        ))}
      </div>
      {hint && <p className="text-[10px] text-muted-foreground">{hint}</p>}
    </div>
  );
}

/** Reliability verdict, confidence indicators and uncertainty measures for one prediction. */
export function ReliabilityCard({ reliability: r, predicted }: { reliability: Reliability; predicted: string }) {
  const style = levelStyle[r.level];
  const Icon = style.icon;
  const marks = r.thresholds ? [r.thresholds.confidence_moderate, r.thresholds.confidence_high] : undefined;
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="text-sm">Reliability analysis</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className={cn("flex items-start gap-3 rounded-lg border px-3 py-2.5", style.cls)}>
          <Icon className="mt-0.5 h-5 w-5 shrink-0" />
          <div className="space-y-0.5">
            <p className="text-sm font-semibold">{style.label}</p>
            <p className="font-mono text-xs opacity-90">
              Prediction: {predicted} · Confidence: {pct(r.calibrated_confidence ?? r.raw_confidence)}
              {r.calibrated ? " (calibrated)" : " (raw)"}
            </p>
          </div>
        </div>
        {r.warning && (
          <p className={cn("flex items-start gap-2 text-xs", r.level === "low" ? "text-destructive" : "text-muted-foreground")}>
            <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>
              {r.warning}{" "}
              {r.level === "unavailable" && (
                <Link to="/reliability" className="text-primary underline-offset-2 hover:underline">
                  Calibrate in the Reliability Analyzer.
                </Link>
              )}
            </span>
          </p>
        )}

        <Meter label="Raw softmax confidence" value={r.raw_confidence} hint="Model output: not a probability of being correct" />
        <Meter
          label={`Calibrated confidence${r.temperature ? ` (T = ${r.temperature.toFixed(3)})` : ""}`}
          value={r.calibrated_confidence}
          marks={marks}
          hint={r.thresholds ? "Ticks = Moderate / High thresholds chosen on validation data" : "Requires a calibration run"}
        />

        <dl className="grid grid-cols-2 gap-3 border-t pt-3 text-xs">
          <div>
            <dt className="text-muted-foreground">Normalised entropy</dt>
            <dd className="font-mono">{r.entropy_normalized.toFixed(3)}</dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Top-2 margin</dt>
            <dd className="font-mono">{pct(r.margin)}</dd>
          </div>
          {r.mc_dropout && (
            <>
              <div>
                <dt className="text-muted-foreground">MC mutual information</dt>
                <dd className="font-mono">{r.mc_dropout.mutual_information.toFixed(4)} nats</dd>
              </div>
              <div>
                <dt className="text-muted-foreground">MC std (pred. class)</dt>
                <dd className="font-mono">
                  {r.mc_dropout.predicted_class_std.toFixed(4)} · {r.mc_dropout.passes} passes
                </dd>
              </div>
            </>
          )}
        </dl>
      </CardContent>
    </Card>
  );
}
