import { Check, Lock } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { PageHeader } from "@/components/common/page-header";
import { RuntimeBanner } from "@/components/models/runtime-banner";
import { StepAnalyze } from "@/components/workflow/step-analyze";
import { StepData } from "@/components/workflow/step-data";
import { StepTrain } from "@/components/workflow/step-train";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";

type Step = 1 | 2 | 3;

/**
 * One workflow: (1) build training data -> (2) train a model -> (3) analyse an input signal
 * with a trained model. Step 3 stays locked until a trained model exists.
 */
export default function WorkflowPage() {
  const runtime = useApi(api.mlRuntime);
  const [pollMs, setPollMs] = useState<number>();
  const datasets = useApi(api.listDatasets, { pollMs });
  const models = useApi(api.listModels);
  const [step, setStep] = useState<Step>(1);
  const [datasetId, setDatasetId] = useState<number>();
  const [modelId, setModelId] = useState<number>();
  const [training, setTraining] = useState(false);

  const list = datasets.data ?? [];
  const trained = (models.data ?? []).filter((m) => m.status === "trained");
  const usable = list.filter((d) => d.status === "ready" || d.status === "registered");
  const busy = list.some((d) => d.status === "generating" || d.status === "ingesting");
  useEffect(() => setPollMs(busy || training ? 2500 : undefined), [busy, training]);
  useEffect(() => {
    if (datasetId === undefined && usable.length) setDatasetId(usable[0].id);
  }, [usable, datasetId]);
  // first visit: jump to the furthest step that is possible
  useEffect(() => {
    if (models.data && datasets.data && step === 1) setStep(trained.length ? 3 : usable.length ? 2 : 1);
  }, [models.data !== undefined, datasets.data !== undefined]); // eslint-disable-line react-hooks/exhaustive-deps

  const onTrained = useCallback(() => { models.refetch(); datasets.refetch(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const onRunning = useCallback((r: boolean) => setTraining(r), []);
  const dataset = list.find((d) => d.id === datasetId);

  const steps: { n: Step; title: string; sub: string; done: boolean; locked: boolean }[] = [
    { n: 1, title: "Training data", sub: `${usable.length} dataset(s) available`, done: usable.length > 0, locked: false },
    { n: 2, title: "Train model", sub: training ? "training in progress…" : `${trained.length} trained model(s)`, done: trained.length > 0, locked: usable.length === 0 },
    { n: 3, title: "Analyse signal", sub: trained.length ? "upload an input, choose a model" : "requires a trained model", done: false, locked: trained.length === 0 },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Workspace"
        title="Signal Intelligence Workflow"
        description="Train the deep-learning classifier on RF datasets first, then upload an input signal and analyse it with a model you trained. Every result is also shown in the dashboard tabs."
      />
      <RuntimeBanner runtime={runtime.data} />

      <nav aria-label="Workflow steps" className="grid gap-3 sm:grid-cols-3">
        {steps.map((s) => (
          <button key={s.n} type="button" disabled={s.locked} onClick={() => setStep(s.n)} aria-current={step === s.n ? "step" : undefined}
            className={cn("flex items-center gap-3 rounded-lg border bg-card px-4 py-3 text-left transition-colors",
              step === s.n ? "border-primary ring-1 ring-primary" : "hover:border-primary/40",
              s.locked && "cursor-not-allowed opacity-60")}>
            <span className={cn("flex h-8 w-8 shrink-0 items-center justify-center rounded-full border-2 font-mono text-sm font-semibold",
              s.done ? "border-success bg-success text-white" : step === s.n ? "border-primary text-primary" : "border-pending text-muted-foreground")}>
              {s.done ? <Check className="h-4 w-4" strokeWidth={3} /> : s.locked ? <Lock className="h-3.5 w-3.5" /> : s.n}
            </span>
            <span className="min-w-0">
              <span className="block text-sm font-semibold">Step {s.n} · {s.title}</span>
              <span className="block truncate text-xs text-muted-foreground">{s.sub}</span>
            </span>
          </button>
        ))}
      </nav>

      {step === 1 && (
        <>
          <StepData datasets={list} loading={datasets.loading} refetch={datasets.refetch} selectedId={datasetId}
            onSelect={setDatasetId} locked={training} />
          <div className="flex justify-end">
            <button type="button" disabled={!dataset} onClick={() => setStep(2)}
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              Next: train a model on {dataset?.name ?? "the selected dataset"} →
            </button>
          </div>
        </>
      )}
      {step === 2 && (
        <StepTrain datasets={list} datasetId={datasetId} onSelectDataset={setDatasetId} trained={trained} tfAvailable={!!runtime.data?.tensorflow_available}
          onTrained={onTrained} onRunningChange={onRunning}
          onContinue={(id) => { setModelId(id); setStep(3); }} />
      )}
      {step === 3 && (
        <StepAnalyze trained={trained} modelId={modelId} onModelChange={setModelId} tfAvailable={!!runtime.data?.tensorflow_available} />
      )}
    </div>
  );
}
