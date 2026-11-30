import { Loader2, Play } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import type { TrainConfig } from "@/types/api";

const defaults: TrainConfig = {
  epochs: 40,
  batch_size: 256,
  learning_rate: 0.001,
  patience: 8,
  dropout: 0.5,
  seed: 42,
  normalization: "unit_energy",
};

const fields: { key: keyof Omit<TrainConfig, "normalization">; label: string; step?: string }[] = [
  { key: "epochs", label: "Max epochs" },
  { key: "batch_size", label: "Batch size" },
  { key: "learning_rate", label: "Learning rate", step: "0.0001" },
  { key: "patience", label: "Early-stop patience" },
  { key: "dropout", label: "Dropout", step: "0.05" },
  { key: "seed", label: "Seed" },
];

export function TrainForm({ disabled, onStarted }: { disabled: boolean; onStarted: (id: number) => void }) {
  const datasets = useApi(api.listDatasets);
  const ready = (datasets.data ?? []).filter((d) => d.status === "ready");
  const [datasetId, setDatasetId] = useState<number>();
  const splits = useApi(() => api.listSplits(datasetId!), { key: datasetId, enabled: datasetId !== undefined });
  const cleanSplits = (splits.data ?? []).filter((s) => s.leakage_report.passed);
  const [splitId, setSplitId] = useState<number>();
  const [cfg, setCfg] = useState<TrainConfig>(defaults);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  useEffect(() => {
    if (datasetId === undefined && ready.length) setDatasetId(ready[0].id);
  }, [ready, datasetId]);
  useEffect(() => {
    if (!cleanSplits.some((s) => s.id === splitId)) setSplitId(cleanSplits[0]?.id);
  }, [cleanSplits, splitId]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (datasetId === undefined || splitId === undefined) return;
    setBusy(true);
    setError(undefined);
    try {
      const rec = await api.trainModel({ dataset_id: datasetId, split_id: splitId, ...cfg });
      onStarted(rec.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Train 1D-CNN classifier</CardTitle>
        <CardDescription>
          Trains on the split's train frames and validates on its val frames. The best checkpoint (lowest val loss) is
          kept, and the test frames are used once afterwards for evaluation.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <form className="space-y-4" onSubmit={(e) => void submit(e)}>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <Label>Dataset</Label>
              <Select value={datasetId ? String(datasetId) : undefined} onValueChange={(v) => setDatasetId(Number(v))}>
                <SelectTrigger>
                  <SelectValue placeholder={ready.length ? "Select dataset" : "No ingested dataset"} />
                </SelectTrigger>
                <SelectContent>
                  {ready.map((d) => (
                    <SelectItem key={d.id} value={String(d.id)}>
                      {d.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label>Split</Label>
              <Select value={splitId ? String(splitId) : undefined} onValueChange={(v) => setSplitId(Number(v))}>
                <SelectTrigger>
                  <SelectValue placeholder={cleanSplits.length ? "Select split" : "Create a split in Dataset Explorer"} />
                </SelectTrigger>
                <SelectContent>
                  {cleanSplits.map((s) => (
                    <SelectItem key={s.id} value={String(s.id)}>
                      #{s.id} {s.name} ({s.train_count}/{s.val_count}/{s.test_count})
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3">
            {fields.map((f) => (
              <div key={f.key} className="space-y-2">
                <Label htmlFor={`t-${f.key}`}>{f.label}</Label>
                <Input
                  id={`t-${f.key}`}
                  type="number"
                  step={f.step ?? "1"}
                  className="font-mono"
                  value={cfg[f.key]}
                  onChange={(e) => setCfg({ ...cfg, [f.key]: Number(e.target.value) })}
                />
              </div>
            ))}
          </div>
          <div className="space-y-2">
            <Label>Per-frame normalisation (also applied at inference)</Label>
            <Select value={cfg.normalization} onValueChange={(v) => setCfg({ ...cfg, normalization: v as TrainConfig["normalization"] })}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="unit_energy">Unit energy (recommended)</SelectItem>
                <SelectItem value="max_abs">Peak (max |x|)</SelectItem>
                <SelectItem value="none">None (raw amplitudes)</SelectItem>
              </SelectContent>
            </Select>
          </div>
          {error && <p className="text-xs text-destructive">{error}</p>}
          <Button type="submit" disabled={disabled || busy || datasetId === undefined || splitId === undefined}>
            {busy ? <Loader2 className="animate-spin" /> : <Play />} Start training
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
