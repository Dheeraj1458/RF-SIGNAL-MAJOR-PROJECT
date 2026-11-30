import { CircleAlert, Cpu, Loader2, Play, Plus, RotateCcw, Settings as SettingsIcon, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { PipelineStepper, type PipelineStage } from "@/components/analyzer/pipeline-stepper";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { pipelineApi, subscribeRun, type PipelineRun } from "@/lib/pipeline";
import { cn, formatDate } from "@/lib/utils";
import type { Dataset, ModelRecord } from "@/types/api";
import { TrainingDoneModal } from "./training-done-modal";

const LABELS = ["Dataset Validation", "Ingestion & Statistics", "Train / Val / Test Split", "Model Training",
  "Test-Split Evaluation", "Calibration & Reliability", "Result Generation"];
const pct = (v: number | null | undefined, d = 2) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);
const isActive = (r: PipelineRun) => r.status === "running" || r.status === "queued";
const variant: Record<PipelineRun["status"], BadgeProps["variant"]> = {
  queued: "secondary", running: "default", completed: "success", failed: "destructive", cancelled: "warning",
};

function RunCard({
  run, datasetName, modelExists, cancelling, onCancel, onRetry,
}: {
  run: PipelineRun;
  datasetName?: string;
  modelExists: boolean;
  cancelling: boolean;
  onCancel: () => void;
  onRetry: () => void;
}) {
  const stages: PipelineStage[] = run.stages.map((s, i) => ({
    key: s.key, label: LABELS[i] ?? s.label, status: s.status, durationMs: s.duration_ms, error: s.error ?? undefined,
  }));
  const current = run.stages.find((s) => s.status === "processing");
  const failed = run.stages.find((s) => s.status === "failed");
  const last = run.detail?.last;
  return (
    <Card>
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 space-y-0 border-b px-5 py-3">
        <div className="min-w-0">
          <p className="eyebrow">Training run #{run.id} · {datasetName ?? `dataset #${run.dataset_id}`}</p>
          <p className="flex items-center gap-2 text-sm font-medium">
            <Badge variant={variant[run.status]}>{run.status}</Badge>
            {run.status === "queued" && `waiting for a free slot${run.queue_position ? ` · position ${run.queue_position}` : ""}`}
            {run.status === "running" && current && `Stage ${run.stages.indexOf(current) + 1} of 7: ${LABELS[run.stages.indexOf(current)]}`}
            {run.status === "completed" && (modelExists ? `model #${run.model_id} trained` : `model #${run.model_id} (since deleted)`)}
            {run.status === "failed" && `failed at ${failed ? LABELS[run.stages.indexOf(failed)] : "a stage"}`}
          </p>
        </div>
        <div className="flex items-center gap-3">
          {isActive(run) && (
            <Button size="sm" variant="outline" disabled={cancelling} onClick={onCancel}>
              {cancelling ? <Loader2 className="animate-spin" /> : <Square />} {cancelling ? "Cancelling…" : "Cancel"}
            </Button>
          )}
          <div className="h-1.5 w-32 overflow-hidden rounded-full bg-muted">
            <div className={cn("h-full transition-[width] duration-500",
              run.status === "completed" ? "bg-success" : run.status === "failed" || run.status === "cancelled" ? "bg-destructive" : "bg-signal")}
              style={{ width: `${run.progress}%` }} />
          </div>
          <span className="w-11 text-right font-mono text-sm font-semibold">{run.progress}%</span>
        </div>
      </CardHeader>
      <CardContent className="space-y-4 px-3 py-5 sm:px-5">
        <PipelineStepper stages={stages} />
        {run.status === "running" && run.detail?.stage === "training" && (
          <div className="grid grid-cols-2 gap-3 rounded-md border bg-muted/60 px-4 py-3 text-xs sm:grid-cols-5">
            <div><p className="eyebrow">Epoch</p><p className="font-mono text-sm">{run.detail.epoch} / {run.detail.epochs}</p></div>
            <div><p className="eyebrow">Loss</p><p className="font-mono text-sm">{last?.loss?.toFixed(4) ?? "—"}</p></div>
            <div><p className="eyebrow">Accuracy</p><p className="font-mono text-sm">{pct(last?.accuracy)}</p></div>
            <div><p className="eyebrow">Val loss</p><p className="font-mono text-sm">{last?.val_loss?.toFixed(4) ?? "—"}</p></div>
            <div><p className="eyebrow">Val accuracy</p><p className="font-mono text-sm">{pct(last?.val_accuracy)}</p></div>
          </div>
        )}
        {(run.status === "failed" || run.status === "cancelled") && (
          <div className="flex flex-wrap items-start justify-between gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-4 py-3">
            <p className="flex items-start gap-2 text-xs"><CircleAlert className="mt-0.5 h-4 w-4 shrink-0 text-destructive" /><span>{run.error_message}</span></p>
            <Button size="sm" variant="outline" onClick={onRetry}><RotateCcw /> Retry</Button>
          </div>
        )}
        {run.status === "completed" && run.summary && (
          <div className="grid grid-cols-2 gap-3 rounded-md border bg-success/5 px-4 py-3 text-xs sm:grid-cols-5">
            {[
              ["Test accuracy", pct(run.summary.test_accuracy)], ["Top-3 accuracy", pct(run.summary.test_top3_accuracy)],
              ["Macro F1", pct(run.summary.test_macro_f1)], ["ECE (calibrated)", pct(run.summary.test_ece_after)],
              ["Test inputs exported", String(run.summary.samples_exported)],
            ].map(([k, v]) => <div key={k}><p className="eyebrow">{k}</p><p className="font-mono text-sm">{v}</p></div>)}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export function StepTrain({
  datasets, datasetId, onSelectDataset, trained, tfAvailable, onTrained, onContinue, onRunningChange,
}: {
  datasets: Dataset[];
  datasetId?: number;
  onSelectDataset: (id: number) => void;
  trained: ModelRecord[];
  tfAvailable: boolean;
  onTrained: () => void;
  onContinue: (modelId: number) => void;
  onRunningChange: (running: boolean) => void;
}) {
  const settings = useApi(api.getSettings);
  const listed = useApi(pipelineApi.list);
  const [live, setLive] = useState<Record<number, PipelineRun>>({});
  const [cancelling, setCancelling] = useState<Record<number, boolean>>({});
  const [error, setError] = useState<string>();
  const [starting, setStarting] = useState(false);
  const [doneRun, setDoneRun] = useState<PipelineRun>();
  const subs = useRef<Map<number, () => void>>(new Map());
  const prevStatus = useRef<Map<number, string>>(new Map());

  const follow = useCallback((id: number) => {
    if (subs.current.has(id)) return;
    subs.current.set(id, subscribeRun(id, (s) => {
      setLive((m) => ({ ...m, [id]: s }));
      const before = prevStatus.current.get(id);
      if (s.status === "completed" && before && before !== "completed") setDoneRun(s);
      prevStatus.current.set(id, s.status);
    }, () => {
      subs.current.get(id)?.();
      subs.current.delete(id);
      listed.refetch();
      onTrained();
    }));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { subs.current.forEach((u) => u()); subs.current.clear(); }, []);

  // merge listed runs with live snapshots; follow every active one (survives reloads)
  const runs = (listed.data ?? []).map((r) => live[r.id] ?? r);
  Object.values(live).forEach((r) => { if (!runs.some((x) => x.id === r.id)) runs.unshift(r); });
  runs.sort((a, b) => b.id - a.id);
  useEffect(() => {
    for (const r of runs) {
      if (!prevStatus.current.has(r.id)) prevStatus.current.set(r.id, r.status);
      if (isActive(r)) follow(r.id);
    }
  }); // eslint-disable-line react-hooks/exhaustive-deps

  const active = runs.filter(isActive);
  const latestFinished = runs.find((r) => !isActive(r));
  useEffect(() => onRunningChange(active.length > 0), [active.length, onRunningChange]);

  const usable = datasets.filter((d) => d.status === "ready" || d.status === "registered");
  const dataset = datasets.find((d) => d.id === datasetId);
  const nameOf = (id: number | null) => datasets.find((d) => d.id === id)?.name;
  const limit = settings.data?.max_parallel_runs ?? 2;
  const running = active.filter((r) => r.status === "running").length;

  async function start(dsId = datasetId) {
    if (!dsId || starting) return;
    setStarting(true);
    setError(undefined);
    try {
      const r = await pipelineApi.start(dsId);
      prevStatus.current.set(r.id, r.status);
      setLive((m) => ({ ...m, [r.id]: r }));
      follow(r.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  }
  async function cancel(id: number) {
    if (cancelling[id]) return;
    setCancelling((c) => ({ ...c, [id]: true }));
    try {
      await pipelineApi.cancel(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setCancelling((c) => ({ ...c, [id]: false }));
    }
  }
  const cfg = settings.data;

  return (
    <div className="space-y-5">
      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="pb-3">
            <CardTitle>New training run</CardTitle>
            <CardDescription>
              Up to {limit} run(s) execute simultaneously (Settings → Execution); further runs wait in a queue and start automatically.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1.5">
              <Label className="text-xs">Dataset for this run</Label>
              <Select value={datasetId ? String(datasetId) : undefined} onValueChange={(v) => onSelectDataset(Number(v))}>
                <SelectTrigger className="h-8 text-xs"><SelectValue placeholder="Select a dataset (step 1)" /></SelectTrigger>
                <SelectContent>
                  {usable.map((d) => <SelectItem key={d.id} value={String(d.id)}>{d.name} · {d.num_samples?.toLocaleString() ?? "not ingested yet"} frames</SelectItem>)}
                </SelectContent>
              </Select>
            </div>
            {cfg ? (
              <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
                {[
                  ["Split", `${Math.round(cfg.train_ratio * 100)}/${Math.round(cfg.val_ratio * 100)}/${Math.round(cfg.test_ratio * 100)} · seed ${cfg.split_seed}`],
                  ["Model", `1D-CNN · ${cfg.sample_length}×2 · ${cfg.normalization}`],
                  ["Training", `${cfg.epochs} epochs max · batch ${cfg.batch_size} · lr ${cfg.learning_rate}`],
                  ["Regularisation", `dropout ${cfg.dropout} · patience ${cfg.patience}`],
                  ["Calibration", `${cfg.calibration_bins} bins · MC ${cfg.calibration_mc_passes ? `${cfg.calibration_mc_passes} passes` : "off"}`],
                  ["Test inputs exported", `${cfg.export_samples_per_cell} per class × SNR`],
                ].map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-3 border-b py-1"><dt className="text-muted-foreground">{k}</dt><dd className="text-right font-mono">{v}</dd></div>
                ))}
              </dl>
            ) : <Skeleton className="h-20 w-full" />}
          </CardContent>
        </Card>
        <Card>
          <CardContent className="flex h-full flex-col justify-center gap-3 p-5">
            <Button size="lg" disabled={!dataset || starting || !tfAvailable} onClick={() => void start()}>
              {starting ? <Loader2 className="animate-spin" /> : active.length ? <Plus /> : <Play />}
              {active.length ? "START ANOTHER RUN" : "RUN TRAINING PIPELINE"}
            </Button>
            <p className="text-center text-[11px] text-muted-foreground">
              {running} running · {active.length - running} queued · limit {limit}
            </p>
            <Button asChild size="sm" variant="ghost"><Link to="/settings"><SettingsIcon /> Edit training configuration</Link></Button>
            {error && <p className="text-xs text-destructive">{error}</p>}
          </CardContent>
        </Card>
      </div>

      {active.map((r) => (
        <RunCard key={r.id} run={r} datasetName={nameOf(r.dataset_id)} modelExists={trained.some((m) => m.id === r.model_id)}
          cancelling={!!cancelling[r.id]} onCancel={() => void cancel(r.id)} onRetry={() => void start(r.dataset_id ?? undefined)} />
      ))}
      {!active.length && latestFinished && (
        <RunCard run={latestFinished} datasetName={nameOf(latestFinished.dataset_id)} modelExists={trained.some((m) => m.id === latestFinished.model_id)}
          cancelling={false} onCancel={() => undefined} onRetry={() => void start(latestFinished.dataset_id ?? undefined)} />
      )}
      {!active.length && !latestFinished && (
        <Card><CardContent className="py-6 text-center text-xs text-muted-foreground">No training run yet.</CardContent></Card>
      )}

      {runs.length > 1 && (
        <Card>
          <CardHeader className="pb-3"><CardTitle>Training runs</CardTitle></CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Run</TableHead><TableHead>Dataset</TableHead><TableHead>Status</TableHead>
                  <TableHead className="text-right">Progress</TableHead><TableHead className="text-right">Test acc.</TableHead><TableHead>Model</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {runs.map((r) => (
                  <TableRow key={r.id}>
                    <TableCell className="font-mono text-xs">#{r.id}</TableCell>
                    <TableCell className="max-w-48 truncate text-xs">{nameOf(r.dataset_id) ?? "—"}</TableCell>
                    <TableCell><Badge variant={variant[r.status]}>{r.status}</Badge></TableCell>
                    <TableCell className="text-right font-mono text-xs">{r.progress}%</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(r.summary?.test_accuracy)}</TableCell>
                    <TableCell className="font-mono text-xs">
                      {r.model_id ? (trained.some((m) => m.id === r.model_id) ? `#${r.model_id}` : `#${r.model_id} (deleted)`) : "—"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2"><Cpu className="h-4 w-4 text-primary" /> Trained models</CardTitle>
          <CardDescription>Available for signal analysis in step 3</CardDescription>
        </CardHeader>
        <CardContent>
          {!trained.length ? (
            <p className="text-xs text-muted-foreground">No trained model yet: run the training pipeline above.</p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead><TableHead>Trained</TableHead><TableHead className="text-right">Test acc.</TableHead>
                  <TableHead className="text-right">Macro F1</TableHead><TableHead className="w-28" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {trained.map((m) => (
                  <TableRow key={m.id}>
                    <TableCell><p className="text-xs font-medium">#{m.id} {m.name}</p><Badge variant="outline" className="mt-0.5 text-[10px]">{m.architecture}</Badge></TableCell>
                    <TableCell className="text-xs text-muted-foreground">{m.trained_at ? formatDate(m.trained_at) : "—"}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(m.summary?.test_accuracy)}</TableCell>
                    <TableCell className="text-right font-mono text-xs">{pct(m.summary?.test_macro_f1)}</TableCell>
                    <TableCell className="text-right"><Button size="sm" variant="outline" onClick={() => onContinue(m.id)}>Use model</Button></TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {doneRun?.summary && (
        <TrainingDoneModal run={doneRun} onClose={() => setDoneRun(undefined)}
          onContinue={() => { const id = doneRun.summary!.model_id; setDoneRun(undefined); onContinue(id); }} />
      )}
    </div>
  );
}
