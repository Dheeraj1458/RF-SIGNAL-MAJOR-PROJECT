import { Cpu, Loader2, RefreshCw, Square } from "lucide-react";
import { ConfirmDelete } from "@/components/common/confirm-delete";
import { useEffect, useState } from "react";

import { EmptyState } from "@/components/common/empty-state";
import { PageHeader } from "@/components/common/page-header";
import { EvaluationView } from "@/components/models/evaluation-view";
import { ReportButtons } from "@/components/models/report-buttons";
import { RuntimeBanner } from "@/components/models/runtime-banner";
import { TrainForm } from "@/components/models/train-form";
import { TrainingCurves } from "@/components/models/training-curves";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn, formatDate } from "@/lib/utils";
import type { ModelRecord, ModelStatus } from "@/types/api";

const statusVariant: Record<ModelStatus, BadgeProps["variant"]> = {
  untrained: "secondary",
  queued: "warning",
  training: "warning",
  trained: "success",
  failed: "destructive",
  cancelled: "secondary",
};

const active = (m: ModelRecord) => m.status === "queued" || m.status === "training";
const pct = (v: number | undefined | null) => (v === undefined || v === null ? "—" : `${(v * 100).toFixed(2)}%`);

function Progress({ m }: { m: ModelRecord }) {
  const p = m.progress;
  if (!p) return null;
  const frac = p.epochs ? (p.epoch ?? 0) / p.epochs : 0;
  return (
    <div className="mt-1 space-y-1">
      <div className="h-1.5 w-40 overflow-hidden rounded-full bg-muted">
        <div className="h-full bg-primary transition-all" style={{ width: `${Math.round(frac * 100)}%` }} />
      </div>
      <p className="font-mono text-[10px] text-muted-foreground">
        {p.phase}
        {p.epochs ? ` · epoch ${p.epoch ?? 0}/${p.epochs}` : ""}
        {p.elapsed_seconds ? ` · ${Math.round(p.elapsed_seconds)} s` : ""}
      </p>
    </div>
  );
}

export default function PerformancePage() {
  const runtime = useApi(api.mlRuntime);
  const [pollMs, setPollMs] = useState<number>();
  const models = useApi(api.listModels, { pollMs });
  const list = models.data ?? [];
  const anyActive = list.some(active);
  useEffect(() => setPollMs(anyActive ? 3000 : undefined), [anyActive]);

  const [selectedId, setSelectedId] = useState<number>();
  useEffect(() => {
    if (selectedId === undefined || !list.some((m) => m.id === selectedId)) {
      setSelectedId((list.find(active) ?? list.find((m) => m.status === "trained") ?? list[0])?.id);
    }
  }, [list, selectedId]);
  const selected = list.find((m) => m.id === selectedId);

  const evaluation = useApi(() => api.modelEvaluation(selected!.id), {
    key: `${selected?.id}|${selected?.status}`,
    enabled: selected?.status === "trained",
  });
  const [actionError, setActionError] = useState<string>();

  async function act(fn: () => Promise<unknown>) {
    setActionError(undefined);
    try {
      await fn();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      models.refetch();
      runtime.refetch();
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Analysis"
        title="Model Evaluation"
        description="Train the 1D-CNN classifier and inspect its measured test-split performance."
        actions={
          <Button variant="outline" size="sm" onClick={() => models.refetch()}>
            <RefreshCw className={cn(models.loading && "animate-spin")} /> Refresh
          </Button>
        }
      />
      <RuntimeBanner runtime={runtime.data} />

      <div className="grid gap-6 xl:grid-cols-5">
        <div className="xl:col-span-2">
          <TrainForm
            disabled={!runtime.data?.tensorflow_available || anyActive}
            onStarted={(id) => {
              setSelectedId(id);
              models.refetch();
            }}
          />
        </div>

        <Card className="xl:col-span-3">
          <CardHeader>
            <CardTitle>Models</CardTitle>
            <CardDescription>A model is marked trained only after training and evaluation finish</CardDescription>
          </CardHeader>
          <CardContent>
            {models.loading && !models.data ? (
              <Skeleton className="h-24 w-full" />
            ) : list.length === 0 ? (
              <EmptyState icon={Cpu} title="No models yet" description="Start a training run to create the first classifier." />
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Model</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="text-right">Test acc.</TableHead>
                    <TableHead className="text-right">Macro F1</TableHead>
                    <TableHead className="w-20" />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {list.map((m) => (
                    <TableRow
                      key={m.id}
                      onClick={() => setSelectedId(m.id)}
                      className={cn("cursor-pointer", m.id === selectedId && "bg-primary/5")}
                    >
                      <TableCell>
                        <p className="font-medium">
                          #{m.id} {m.name}
                        </p>
                        <p className="font-mono text-[11px] text-muted-foreground">
                          {m.architecture} · {formatDate(m.created_at)}
                        </p>
                        {active(m) && <Progress m={m} />}
                        {m.error_message && <p className="mt-1 max-w-md text-[11px] text-destructive">{m.error_message}</p>}
                      </TableCell>
                      <TableCell>
                        <Badge variant={statusVariant[m.status] ?? "secondary"}>
                          {active(m) && <Loader2 className="h-3 w-3 animate-spin" />}
                          {m.status}
                        </Badge>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">{pct(m.summary?.test_accuracy)}</TableCell>
                      <TableCell className="text-right font-mono text-xs">{pct(m.summary?.test_macro_f1)}</TableCell>
                      <TableCell>
                        <div className="flex justify-end" onClick={(e) => e.stopPropagation()}>
                          {active(m) ? (
                            <Button variant="ghost" size="icon" className="h-8 w-8" aria-label="Cancel training" title="Cancel" onClick={() => void act(() => api.cancelTraining(m.id))}>
                              <Square />
                            </Button>
                          ) : (
                            <ConfirmDelete label={`Delete model ${m.id}`} onConfirm={() => act(() => api.deleteModel(m.id))} />
                          )}
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            {actionError && <p className="mt-3 text-xs text-destructive">{actionError}</p>}
          </CardContent>
        </Card>
      </div>

      {selected && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold tracking-tight">
              #{selected.id} {selected.name}
            </h2>
            <Badge variant={statusVariant[selected.status] ?? "secondary"}>{selected.status}</Badge>
            {selected.status === "trained" && (
              <div className="ml-auto">
                <ReportButtons modelId={selected.id} />
              </div>
            )}
            {selected.config && (
              <span className="font-mono text-[11px] text-muted-foreground">
                lr {selected.config.learning_rate} · batch {selected.config.batch_size} · dropout {selected.config.dropout} ·{" "}
                {selected.config.normalization} · seed {selected.config.seed}
                {selected.training_seconds ? ` · ${Math.round(selected.training_seconds)} s` : ""}
                {selected.best_epoch ? ` · best epoch ${selected.best_epoch}` : ""}
              </span>
            )}
          </div>

          {selected.history && (selected.history.loss?.length ?? 0) > 0 ? (
            <TrainingCurves history={selected.history} bestEpoch={selected.best_epoch} />
          ) : (
            active(selected) && (
              <EmptyState icon={Loader2} title="Waiting for the first epoch…" description="Curves appear after each completed epoch." />
            )
          )}

          {selected.status === "trained" &&
            (evaluation.data ? (
              <EvaluationView evaluation={evaluation.data} />
            ) : evaluation.error ? (
              <p className="text-sm text-destructive">{evaluation.error.message}</p>
            ) : (
              <Skeleton className="h-96 w-full" />
            ))}
          {selected.status !== "trained" && !active(selected) && (
            <p className="text-sm text-muted-foreground">
              This model has no evaluation because training did not complete.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
