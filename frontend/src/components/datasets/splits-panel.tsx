import { CircleCheck, Loader2, Plus, Scissors, TriangleAlert } from "lucide-react";
import { ConfirmDelete } from "@/components/common/confirm-delete";
import { useState, type FormEvent } from "react";

import { EmptyState } from "@/components/common/empty-state";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import type { SplitStrategy } from "@/types/api";

export function SplitsPanel({ datasetId }: { datasetId: number }) {
  const splits = useApi(() => api.listSplits(datasetId), { key: datasetId });
  const [strategy, setStrategy] = useState<SplitStrategy>("stratified_random");
  const [seed, setSeed] = useState(42);
  const [ratios, setRatios] = useState({ train: 70, val: 15, test: 15 });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const sum = ratios.train + ratios.val + ratios.test;

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    try {
      await api.createSplit(datasetId, {
        strategy,
        seed,
        train_ratio: ratios.train / 100,
        val_ratio: ratios.val / 100,
        test_ratio: ratios.test / 100,
      });
      splits.refetch();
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
          <Scissors className="h-4 w-4 text-primary" /> Train / validation / test splits
        </CardTitle>
        <CardDescription>
          Stratified per (modulation, SNR) group, persisted to disk, and checked for index overlap and duplicate frames
          across splits. Standardisation statistics are fitted on the training split only.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        <form className="grid gap-4 sm:grid-cols-2 lg:grid-cols-6" onSubmit={(e) => void onSubmit(e)}>
          <div className="space-y-2 lg:col-span-2">
            <Label>Strategy</Label>
            <Select value={strategy} onValueChange={(v) => setStrategy(v as SplitStrategy)}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="stratified_random">Stratified random</SelectItem>
                <SelectItem value="stratified_contiguous">Stratified contiguous</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-2">
            <Label htmlFor="seed">Seed</Label>
            <Input id="seed" type="number" min={0} className="font-mono" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </div>
          {(["train", "val", "test"] as const).map((k) => (
            <div key={k} className="space-y-2">
              <Label htmlFor={`r-${k}`}>{k} %</Label>
              <Input
                id={`r-${k}`}
                type="number"
                min={1}
                max={98}
                className="font-mono"
                value={ratios[k]}
                onChange={(e) => setRatios({ ...ratios, [k]: Number(e.target.value) })}
              />
            </div>
          ))}
          <div className="flex flex-wrap items-center gap-3 sm:col-span-2 lg:col-span-6">
            <Button type="submit" size="sm" disabled={busy || sum !== 100}>
              {busy ? <Loader2 className="animate-spin" /> : <Plus />} Create split
            </Button>
            <span className={sum === 100 ? "text-xs text-muted-foreground" : "text-xs text-destructive"}>
              Ratios sum to {sum}%{sum !== 100 && " (must be 100%)"}
            </span>
            {strategy === "stratified_contiguous" && (
              <span className="text-xs text-muted-foreground">
                Keeps stored order within each group; the dataset does not document frame ordering.
              </span>
            )}
            {error && <span className="text-xs text-destructive">{error}</span>}
          </div>
        </form>

        {splits.data && splits.data.length > 0 ? (
          <div className="grid gap-3 md:grid-cols-2">
            {splits.data.map((s) => {
              const dup = s.leakage_report.duplicate_frames_across_splits;
              return (
                <div key={s.id} className="space-y-3 rounded-lg border bg-muted/20 p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="text-sm font-medium">
                        #{s.id} · {s.name}
                      </p>
                      <p className="font-mono text-[11px] text-muted-foreground">
                        {s.strategy} · seed {s.seed}
                      </p>
                    </div>
                    <div className="flex items-center gap-1">
                      {s.leakage_report.passed ? (
                        <Badge variant="success">
                          <CircleCheck className="h-3 w-3" /> No leakage
                        </Badge>
                      ) : (
                        <Badge variant="warning">
                          <TriangleAlert className="h-3 w-3" /> Leakage found
                        </Badge>
                      )}
                      <ConfirmDelete label={`Delete split ${s.id}`} onConfirm={() => api.deleteSplit(datasetId, s.id).finally(splits.refetch)} />
                    </div>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-center">
                    {(
                      [
                        ["train", s.train_count, s.train_ratio],
                        ["val", s.val_count, s.val_ratio],
                        ["test", s.test_count, s.test_ratio],
                      ] as const
                    ).map(([k, n, r]) => (
                      <div key={k} className="rounded-md bg-background/60 py-2">
                        <p className="text-[10px] uppercase tracking-wider text-muted-foreground">{k}</p>
                        <p className="font-mono text-sm">{n.toLocaleString()}</p>
                        <p className="font-mono text-[10px] text-muted-foreground">{Math.round(r * 100)}%</p>
                      </div>
                    ))}
                  </div>
                  <dl className="space-y-1 font-mono text-[11px] text-muted-foreground">
                    <div className="flex justify-between">
                      <dt>duplicate frames val∈train / test∈train / test∈val</dt>
                      <dd>
                        {dup.val_in_train} / {dup.test_in_train} / {dup.test_in_val}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>train-only I mean / std</dt>
                      <dd>
                        {s.normalization_stats.mean.I.toExponential(2)} / {s.normalization_stats.std.I.toFixed(4)}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt>train-only Q mean / std</dt>
                      <dd>
                        {s.normalization_stats.mean.Q.toExponential(2)} / {s.normalization_stats.std.Q.toFixed(4)}
                      </dd>
                    </div>
                  </dl>
                </div>
              );
            })}
          </div>
        ) : (
          <EmptyState icon={Scissors} title="No splits yet" description="Create a split to fix the test set before training." />
        )}
      </CardContent>
    </Card>
  );
}
