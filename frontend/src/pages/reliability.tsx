import { Cpu, Loader2, Scale, Shuffle, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { EmptyState } from "@/components/common/empty-state";
import { PageHeader } from "@/components/common/page-header";
import { ReportButtons } from "@/components/models/report-buttons";
import { RuntimeBanner } from "@/components/models/runtime-banner";
import { CalibrationForm } from "@/components/reliability/calibration-form";
import { CalibrationResults } from "@/components/reliability/calibration-results";
import { TopK } from "@/components/classification/prediction-results";
import { ReliabilityCard } from "@/components/reliability/reliability-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { ApiError, api } from "@/lib/api";
import { formatDate } from "@/lib/utils";
import type { CalibrationRun, ModelRecord, SamplePrediction } from "@/types/api";

function Concepts() {
  const items = [
    ["Confidence", "The probability the model assigns to its top class. Raw softmax confidence is a model output, not a guarantee."],
    ["Calibration", "Whether confidence matches reality: among predictions made with 80 % confidence, about 80 % should be correct. Measured by ECE, Brier score and reliability diagrams."],
    ["Correctness", "Whether a prediction equals the true label. It is only known for labelled data (test frames), never for an unknown upload."],
    ["Uncertainty", "Entropy and top-2 margin describe how spread out the distribution is; MC-dropout mutual information captures model (epistemic) uncertainty."],
  ];
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Scale className="h-4 w-4 text-primary" /> Four different things
        </CardTitle>
      </CardHeader>
      <CardContent className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {items.map(([k, v]) => (
          <div key={k} className="rounded-lg border bg-muted/20 p-3">
            <p className="text-sm font-medium">{k}</p>
            <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{v}</p>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

function Inspector({ model, calibrated }: { model: ModelRecord; calibrated: boolean }) {
  const [result, setResult] = useState<SamplePrediction>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  async function random() {
    if (!model.dataset_id || !model.split_id) return;
    setBusy(true);
    setError(undefined);
    try {
      const head = await api.listSamples(model.dataset_id, { split_id: model.split_id, subset: "test", limit: 1 });
      const pos = Math.floor(Math.random() * head.total);
      const pick = await api.listSamples(model.dataset_id, { split_id: model.split_id, subset: "test", offset: pos, limit: 1 });
      setResult(await api.predictSample(model.id, pick.items[0].index, 30));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Inspect a test prediction</CardTitle>
        <CardDescription>Random held-out frame, with 30 MC-dropout passes</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <Button variant="outline" onClick={() => void random()} disabled={busy}>
          {busy ? <Loader2 className="animate-spin" /> : <Shuffle />} Classify a random test frame
        </Button>
        {!calibrated && <p className="text-xs text-muted-foreground">Run a calibration first to get a reliability level.</p>}
        {error && <p className="text-xs text-destructive">{error}</p>}
        {result && (
          <>
            <p className="text-xs text-muted-foreground">
              frame #{result.index} · {result.snr_db} dB · true <span className="font-mono text-foreground">{result.true_class}</span> ·{" "}
              {result.correct ? <Badge variant="success">correct</Badge> : <Badge variant="destructive">incorrect</Badge>}
            </p>
            <ReliabilityCard reliability={result.reliability} predicted={result.prediction.predicted_class} />
            <TopK prediction={result.prediction} />
          </>
        )}
      </CardContent>
    </Card>
  );
}

export default function ReliabilityPage() {
  const runtime = useApi(api.mlRuntime);
  const models = useApi(api.listModels);
  const trained = (models.data ?? []).filter((m) => m.status === "trained");
  const [modelId, setModelId] = useState<number>();
  useEffect(() => {
    if ((modelId === undefined || !trained.some((m) => m.id === modelId)) && trained.length) setModelId(trained[0].id);
  }, [trained, modelId]);
  const model = trained.find((m) => m.id === modelId);

  const [override, setOverride] = useState<CalibrationRun>();
  const latest = useApi(() => api.latestCalibration(model!.id), { key: model?.id, enabled: !!model });
  useEffect(() => setOverride(undefined), [model?.id]);
  const notCalibrated = latest.error instanceof ApiError && latest.error.status === 404;
  const run = override ?? (notCalibrated ? undefined : latest.data);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Analysis"
        title="Reliability Analyzer"
        description="How far each prediction can be trusted: calibration, uncertainty, validated reliability levels and their behaviour across SNR and modulation."
      />
      <RuntimeBanner runtime={runtime.data} />

      {models.loading && !models.data ? (
        <Skeleton className="h-64 w-full" />
      ) : !model ? (
        <EmptyState
          icon={Cpu}
          title="No trained model"
          description="Reliability analysis uses a trained model's real validation and test predictions."
          action={
            <Button asChild size="sm">
              <Link to="/performance">Train a model</Link>
            </Button>
          }
        />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <Select value={String(model.id)} onValueChange={(v) => setModelId(Number(v))}>
              <SelectTrigger className="w-80">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {trained.map((m) => (
                  <SelectItem key={m.id} value={String(m.id)}>
                    #{m.id} {m.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {run ? (
              <Badge variant="success">
                <ShieldCheck className="h-3 w-3" /> calibration #{run.id} · {formatDate(run.created_at)}
              </Badge>
            ) : (
              !latest.loading && <Badge variant="warning">not calibrated</Badge>
            )}
            <div className="ml-auto">
              <ReportButtons modelId={model.id} />
            </div>
          </div>

          <div className="grid gap-6 xl:grid-cols-3">
            <div className="space-y-6">
              <CalibrationForm modelId={model.id} onDone={setOverride} />
              <Inspector model={model} calibrated={!!run} />
            </div>
            <div className="xl:col-span-2">
              {latest.loading && !run ? (
                <Skeleton className="h-96 w-full" />
              ) : run ? (
                <CalibrationResults run={run} />
              ) : (
                <EmptyState
                  className="h-full min-h-[320px]"
                  icon={ShieldCheck}
                  title="This model has not been calibrated"
                  description={
                    latest.error && !notCalibrated
                      ? latest.error.message
                      : "Run calibration to fit the temperature and reliability thresholds on validation data and analyse the test split."
                  }
                />
              )}
            </div>
          </div>
        </>
      )}

      <Concepts />
    </div>
  );
}
