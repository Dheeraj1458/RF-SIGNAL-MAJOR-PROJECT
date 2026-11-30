import { Brain, Cpu, Database, Gauge, Loader2, Lock, Monitor, Moon, Play, RotateCcw, Save, SlidersHorizontal, Sun, Undo2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { PageHeader } from "@/components/common/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { useApi } from "@/hooks/use-api";
import { API_BASE_URL, api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useTheme, type Theme } from "@/providers/theme-provider";
import type { AppSettings } from "@/types/api";

type Key = keyof AppSettings;
type Field =
  | { key: Key; label: string; hint: string; kind: "number"; step: string; min: number; max: number; percent?: boolean }
  | { key: Key; label: string; hint: string; kind: "select"; options: [string, string][] }
  | { key: Key; label: string; hint: string; kind: "switch" };

interface Section {
  id: string;
  title: string;
  description: string;
  icon: typeof Database;
  fields: Field[];
}

const NORMS: [string, string][] = [["unit_energy", "Unit energy"], ["max_abs", "Peak (max |x|)"], ["none", "None (raw)"]];

const SECTIONS: Section[] = [
  {
    id: "dataset", title: "Dataset & split", icon: Database,
    description: "How the uploaded dataset is partitioned. Stratified per (modulation, SNR); every split is leakage-checked.",
    fields: [
      { key: "split_strategy", label: "Split strategy", kind: "select", hint: "Random shuffle, or keep stored order per group",
        options: [["stratified_random", "Stratified random"], ["stratified_contiguous", "Stratified contiguous"]] },
      { key: "split_seed", label: "Split seed", kind: "number", step: "1", min: 0, max: 2 ** 31 - 1, hint: "Fixes the test set" },
      { key: "train_ratio", label: "Train", kind: "number", step: "1", min: 0.01, max: 0.98, percent: true, hint: "Share of each group" },
      { key: "val_ratio", label: "Validation", kind: "number", step: "1", min: 0.01, max: 0.98, percent: true, hint: "Early stopping and calibration" },
      { key: "test_ratio", label: "Test", kind: "number", step: "1", min: 0.01, max: 0.98, percent: true, hint: "Used once, for reporting" },
    ],
  },
  {
    id: "model", title: "Model training", icon: Brain,
    description: "1D-CNN hyper-parameters used by the pipeline's training stage.",
    fields: [
      { key: "epochs", label: "Max epochs", kind: "number", step: "1", min: 1, max: 500, hint: "Upper bound; early stopping may end sooner" },
      { key: "batch_size", label: "Batch size", kind: "number", step: "8", min: 8, max: 8192, hint: "Frames per gradient step" },
      { key: "learning_rate", label: "Learning rate", kind: "number", step: "0.0001", min: 0.00001, max: 1, hint: "Adam; halved on plateau" },
      { key: "patience", label: "Early-stop patience", kind: "number", step: "1", min: 1, max: 100, hint: "Epochs without val-loss improvement" },
      { key: "dropout", label: "Dropout", kind: "number", step: "0.05", min: 0, max: 0.95, hint: "Also used by MC-dropout uncertainty" },
      { key: "train_seed", label: "Training seed", kind: "number", step: "1", min: 0, max: 2 ** 31 - 1, hint: "Weight initialisation and shuffling" },
      { key: "normalization", label: "Input normalisation", kind: "select", options: NORMS, hint: "Applied per frame, identically at inference" },
    ],
  },
  {
    id: "pipeline", title: "Pipeline: calibration & reliability", icon: Gauge,
    description: "Calibration stage (fitted on validation, reported on test) and result generation.",
    fields: [
      { key: "calibration_bins", label: "Calibration bins", kind: "number", step: "1", min: 5, max: 50, hint: "ECE / reliability diagram" },
      { key: "target_high_accuracy", label: "High-reliability target", kind: "number", step: "1", min: 0.01, max: 1, percent: true, hint: "Validation accuracy above the High threshold" },
      { key: "target_moderate_accuracy", label: "Moderate target", kind: "number", step: "1", min: 0.01, max: 1, percent: true, hint: "Must not exceed the High target" },
      { key: "calibration_mc_passes", label: "MC-dropout passes", kind: "number", step: "1", min: 0, max: 200, hint: "0 disables the MC analysis" },
      { key: "calibration_mc_samples", label: "MC test subsample", kind: "number", step: "100", min: 10, max: 50000, hint: "passes × samples ≤ 1,000,000" },
      { key: "export_samples_per_cell", label: "Exported test samples", kind: "number", step: "1", min: 0, max: 20, hint: "Real held-out frames per class × SNR for step 3" },
    ],
  },
  {
    id: "execution", title: "Execution options", icon: Play,
    description: "Parallel training runs and defaults for signal-analysis runs.",
    fields: [
      { key: "mc_dropout_passes", label: "MC-dropout passes", kind: "number", step: "1", min: 2, max: 200, hint: "When MC dropout is switched on" },
      { key: "analysis_normalization", label: "Visualisation normalisation", kind: "select", options: NORMS, hint: "For waveform / spectrum charts only" },
      { key: "segment_long_signals", label: "Segment long signals by default", kind: "switch", hint: "Split uploads longer than 128 samples into windows" },
      { key: "max_parallel_runs", label: "Parallel training runs", kind: "number", step: "1", min: 1, max: 4, hint: "Pipelines executing at the same time; extra runs queue" },
    ],
  },
];

const EDITABLE = SECTIONS.flatMap((s) => s.fields.map((f) => f.key));

function clientErrors(d: AppSettings): string[] {
  const e: string[] = [];
  if (Math.abs(d.train_ratio + d.val_ratio + d.test_ratio - 1) > 1e-6) e.push("Train + validation + test must equal 100%.");
  if (d.target_moderate_accuracy > d.target_high_accuracy) e.push("Moderate target must not exceed the High target.");
  if (d.calibration_mc_passes === 1) e.push("MC-dropout passes must be 0 (off) or at least 2.");
  if (d.calibration_mc_passes * d.calibration_mc_samples > 1_000_000) e.push("MC passes × MC samples must not exceed 1,000,000.");
  for (const s of SECTIONS)
    for (const f of s.fields)
      if (f.kind === "number") {
        const v = d[f.key] as number;
        if (!Number.isFinite(v) || v < f.min || v > f.max) e.push(`${f.label} is out of range.`);
      }
  return e;
}

function FieldInput({ field, value, onChange }: { field: Field; value: unknown; onChange: (v: unknown) => void }) {
  const id = `s-${field.key}`;
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id} className="text-xs">{field.label}{field.kind === "number" && field.percent ? " (%)" : ""}</Label>
      {field.kind === "number" && (
        <Input id={id} type="number" step={field.step} className="h-8 font-mono text-xs"
          value={field.percent ? Math.round((value as number) * 10000) / 100 : String(value)}
          onChange={(e) => onChange(field.percent ? Math.round(Number(e.target.value) * 100) / 10000 : Number(e.target.value))} />
      )}
      {field.kind === "select" && (
        <Select value={String(value)} onValueChange={onChange}>
          <SelectTrigger id={id} className="h-8 text-xs"><SelectValue /></SelectTrigger>
          <SelectContent>
            {field.options.map(([v, l]) => <SelectItem key={v} value={v}>{l}</SelectItem>)}
          </SelectContent>
        </Select>
      )}
      {field.kind === "switch" && (
        <div className="flex h-8 items-center"><Switch id={id} checked={!!value} onCheckedChange={onChange} /></div>
      )}
      <p className="text-[10.5px] leading-tight text-muted-foreground">{field.hint}</p>
    </div>
  );
}

function ProjectConfiguration() {
  const remote = useApi(api.getSettings);
  const [draft, setDraft] = useState<AppSettings>();
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string }>();
  useEffect(() => { if (remote.data) setDraft(remote.data); }, [remote.data]);

  const changed = useMemo(
    () => (draft && remote.data ? EDITABLE.filter((k) => JSON.stringify(draft[k]) !== JSON.stringify(remote.data![k])) : []),
    [draft, remote.data],
  );
  const errors = draft ? clientErrors(draft) : [];

  async function persist(fn: () => Promise<AppSettings>, ok: string) {
    setSaving(true);
    setMsg(undefined);
    try {
      const s = await fn();
      setDraft(s);
      remote.refetch();
      setMsg({ ok: true, text: ok });
    } catch (e) {
      setMsg({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  }

  if (!draft) return remote.error ? <p className="text-sm text-destructive">{remote.error.message}</p> : <Skeleton className="h-96 w-full" />;
  const sum = draft.train_ratio + draft.val_ratio + draft.test_ratio;

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2"><Lock className="h-4 w-4 text-primary" /> Core dataset requirements</CardTitle>
          <CardDescription>Fixed by RadioML 2016.10a and the model input contract; every uploaded dataset must satisfy them.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-4 sm:grid-cols-3">
          <div><p className="eyebrow">Dataset format</p><p className="font-mono text-sm">RadioML 2016.10a (.pkl / .tar.bz2)</p></div>
          <div><p className="eyebrow">Frame</p><p className="font-mono text-sm">{draft.sample_length} complex samples · (2, {draft.sample_length}) I/Q</p></div>
          <div>
            <p className="eyebrow">Modulation classes ({draft.modulation_classes.length})</p>
            <div className="mt-1 flex flex-wrap gap-1">
              {draft.modulation_classes.map((c) => <Badge key={c} variant="secondary" className="font-mono text-[10px]">{c}</Badge>)}
            </div>
          </div>
        </CardContent>
      </Card>

      {SECTIONS.map((s) => (
        <Card key={s.id}>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2"><s.icon className="h-4 w-4 text-primary" /> {s.title}</CardTitle>
            <CardDescription>{s.description}</CardDescription>
          </CardHeader>
          <CardContent className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {s.fields.map((f) => (
              <FieldInput key={f.key} field={f} value={draft[f.key]} onChange={(v) => setDraft({ ...draft, [f.key]: v })} />
            ))}
            {s.id === "dataset" && (
              <p className={cn("self-center text-xs", Math.abs(sum - 1) > 1e-6 ? "text-destructive" : "text-muted-foreground")}>
                Sum: {Math.round(sum * 10000) / 100}% {Math.abs(sum - 1) > 1e-6 ? "(must be 100%)" : "✓"}
              </p>
            )}
          </CardContent>
        </Card>
      ))}

      <div className="sticky bottom-2 z-10 flex flex-wrap items-center justify-between gap-3 rounded-md border bg-card px-4 py-3">
        <div className="text-xs">
          {errors.length ? (
            <span className="text-destructive">{errors[0]}</span>
          ) : msg ? (
            <span className={msg.ok ? "text-success" : "text-destructive"}>{msg.text}</span>
          ) : changed.length ? (
            <span className="text-muted-foreground">{changed.length} unsaved change(s): {changed.join(", ")}</span>
          ) : (
            <span className="text-muted-foreground">All settings saved. The next pipeline run will use them.</span>
          )}
        </div>
        <div className="flex gap-2">
          <Button size="sm" variant="ghost" disabled={!changed.length || saving} onClick={() => remote.data && setDraft(remote.data)}>
            <Undo2 /> Discard
          </Button>
          <Button size="sm" variant="outline" disabled={saving} onClick={() => void persist(api.resetSettings, "Defaults restored")}>
            <RotateCcw /> Reset defaults
          </Button>
          <Button size="sm" disabled={saving || !changed.length || errors.length > 0}
            onClick={() => void persist(() => api.updateSettings(Object.fromEntries(changed.map((k) => [k, draft[k]])) as Partial<AppSettings>), "Settings saved")}>
            {saving ? <Loader2 className="animate-spin" /> : <Save />} Save
          </Button>
        </div>
      </div>
    </div>
  );
}

const themeOptions: { value: Theme; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "System", icon: Monitor },
];

function AppearanceCard() {
  const { theme, setTheme } = useTheme();
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle>Theme</CardTitle>
        <CardDescription>Stored in this browser</CardDescription>
      </CardHeader>
      <CardContent className="grid grid-cols-3 gap-2">
        {themeOptions.map((o) => (
          <button key={o.value} type="button" onClick={() => setTheme(o.value)} aria-pressed={theme === o.value}
            className={cn("flex flex-col items-center gap-1.5 rounded-md border p-3 text-xs transition-colors hover:border-primary/50",
              theme === o.value && "border-primary bg-accent text-primary")}>
            <o.icon className="h-4 w-4" /> {o.label}
          </button>
        ))}
      </CardContent>
    </Card>
  );
}

function ConnectionCard() {
  const health = useApi(api.health, { pollMs: 15000 });
  const runtime = useApi(api.mlRuntime, { pollMs: 15000 });
  const online = !!health.data && !health.error;
  const rows: [string, string, boolean][] = [
    ["Status", online ? "online" : health.loading ? "checking…" : "offline", online],
    ["API version", health.data?.version ?? "—", online],
    ["Database", health.data ? (health.data.database ? "connected" : "error") : "—", !!health.data?.database],
    ["TensorFlow", runtime.data ? (runtime.data.tensorflow_available ? runtime.data.tensorflow_version ?? "installed" : "not installed") : "—", !!runtime.data?.tensorflow_available],
    ["Python (API)", runtime.data?.python_version ?? "—", true],
    ["Job running", runtime.data ? (runtime.data.training_in_progress ? "yes" : "no") : "—", true],
  ];
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle>API connection</CardTitle>
        <CardDescription className="break-all font-mono text-[11px]">{API_BASE_URL}</CardDescription>
      </CardHeader>
      <CardContent>
        <dl className="space-y-1 text-xs">
          {rows.map(([k, v, ok]) => (
            <div key={k} className="flex justify-between border-b py-1 last:border-0">
              <dt className="text-muted-foreground">{k}</dt>
              <dd className={cn("font-mono", !ok && "text-destructive")}>{v}</dd>
            </div>
          ))}
        </dl>
        {health.error && <p className="mt-2 text-xs text-destructive">{health.error.message}</p>}
      </CardContent>
    </Card>
  );
}

function ModelDatasetCard() {
  const models = useApi(api.listModels);
  const datasets = useApi(api.listDatasets);
  const latest = (models.data ?? []).find((m) => m.status === "trained");
  const ds = (datasets.data ?? []).find((d) => d.status === "ready");
  const p = (v?: number | null) => (v === undefined || v === null ? "—" : `${(v * 100).toFixed(2)}%`);
  const rows: [string, string][] = [
    ["Dataset", ds ? `${ds.name} (#${ds.id})` : "none ingested"],
    ["Frames / classes", ds ? `${ds.num_samples?.toLocaleString()} / ${ds.num_classes}` : "—"],
    ["SNR range", ds && ds.snr_min_db !== null ? `${ds.snr_min_db} … ${ds.snr_max_db} dB` : "—"],
    ["Latest model", latest ? `#${latest.id}` : "none trained"],
    ["Test accuracy", p(latest?.summary?.test_accuracy)],
    ["Macro F1", p(latest?.summary?.test_macro_f1)],
  ];
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2"><Cpu className="h-4 w-4 text-primary" /> Model & dataset in use</CardTitle>
      </CardHeader>
      <CardContent>
        <dl className="space-y-1 text-xs">
          {rows.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-3 border-b py-1 last:border-0">
              <dt className="text-muted-foreground">{k}</dt>
              <dd className="truncate text-right font-mono">{v}</dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  );
}

export default function SettingsPage() {
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Data & System"
        title="Settings"
        description="Project configuration for the RF signal pipeline: dataset handling, model training, calibration and execution defaults. Saved values are used by the next pipeline or analysis run."
        actions={<Badge variant="outline" className="gap-1"><SlidersHorizontal className="h-3 w-3" /> stored in SQLite</Badge>}
      />
      <div className="grid gap-5 xl:grid-cols-4">
        <div className="xl:col-span-3"><ProjectConfiguration /></div>
        <div className="space-y-5">
          <ConnectionCard />
          <ModelDatasetCard />
          <AppearanceCard />
        </div>
      </div>
    </div>
  );
}
