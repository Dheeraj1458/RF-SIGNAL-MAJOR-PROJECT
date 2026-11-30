import { Loader2, SlidersHorizontal } from "lucide-react";
import { useState, type FormEvent } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";
import type { CalibrationRequest, CalibrationRun } from "@/types/api";

const defaults: CalibrationRequest = {
  n_bins: 15,
  target_high_accuracy: 0.9,
  target_moderate_accuracy: 0.6,
  margin_high: 0.2,
  entropy_low: 0.8,
  mutual_info_low: 0.1,
  min_count: 50,
  mc_passes: 30,
  mc_samples: 2000,
};

const fields: { key: keyof CalibrationRequest; label: string; hint: string; step: string }[] = [
  { key: "target_high_accuracy", label: "High: target accuracy", hint: "Validation accuracy required above the High threshold", step: "0.01" },
  { key: "target_moderate_accuracy", label: "Moderate: target accuracy", hint: "Validation accuracy required above the Moderate threshold", step: "0.01" },
  { key: "margin_high", label: "High: min top-2 margin", hint: "p₁ − p₂ also required for High", step: "0.01" },
  { key: "entropy_low", label: "Low: entropy ≥", hint: "Normalised entropy that forces Low", step: "0.01" },
  { key: "mutual_info_low", label: "Low: MC mutual info ≥", hint: "nats; only when MC dropout is used", step: "0.01" },
  { key: "n_bins", label: "Calibration bins", hint: "Equal-width bins for ECE / diagrams", step: "1" },
  { key: "mc_passes", label: "MC-dropout passes", hint: "0 disables the MC analysis", step: "1" },
  { key: "mc_samples", label: "MC test subsample", hint: "Frames used for the MC analysis", step: "100" },
];

export function CalibrationForm({ modelId, onDone }: { modelId: number; onDone: (run: CalibrationRun) => void }) {
  const [cfg, setCfg] = useState<CalibrationRequest>(defaults);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    try {
      onDone(await api.calibrate(modelId, cfg));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <SlidersHorizontal className="h-4 w-4 text-primary" /> Calibration & thresholds
        </CardTitle>
        <CardDescription>
          Fits the temperature and selects the confidence thresholds on the <b>validation</b> split, then reports every
          metric on the untouched <b>test</b> split.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <form className="space-y-4" onSubmit={(e) => void submit(e)}>
          <div className="grid grid-cols-2 gap-4">
            {fields.map((f) => (
              <div key={f.key} className="space-y-1.5">
                <Label htmlFor={`c-${f.key}`} className="text-xs">
                  {f.label}
                </Label>
                <Input
                  id={`c-${f.key}`}
                  type="number"
                  step={f.step}
                  className="h-8 font-mono text-xs"
                  value={cfg[f.key]}
                  onChange={(e) => setCfg({ ...cfg, [f.key]: Number(e.target.value) })}
                />
                <p className="text-[10px] leading-tight text-muted-foreground">{f.hint}</p>
              </div>
            ))}
          </div>
          {error && <p className="text-xs text-destructive">{error}</p>}
          <Button type="submit" className="w-full" disabled={busy}>
            {busy ? <Loader2 className="animate-spin" /> : <SlidersHorizontal />}
            {busy ? "Calibrating… (predicting validation split)" : "Run calibration"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
