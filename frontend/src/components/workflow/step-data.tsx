import { CircleAlert, Combine, Database, FileUp, Loader2, Radio, Upload, Wand2 } from "lucide-react";
import { ConfirmDelete } from "@/components/common/confirm-delete";
import { useRef, useState, type DragEvent } from "react";

import { EmptyState } from "@/components/common/empty-state";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { pipelineApi, uploadDataset, type GenerateDatasetRequest } from "@/lib/pipeline";
import { cn, formatBytes } from "@/lib/utils";
import type { Dataset } from "@/types/api";

const statusVariant: Record<Dataset["status"], BadgeProps["variant"]> = {
  generating: "warning", registered: "secondary", ingesting: "warning", ready: "success", error: "destructive",
};

function GenerateCard({ onCreated, disabled }: { onCreated: (d: Dataset) => void; disabled: boolean }) {
  const [cfg, setCfg] = useState<GenerateDatasetRequest>({
    frames_per_cell: 500, snr_min: -20, snr_max: 18, snr_step: 2, seed: 2024,
    channel: { timing_offset: true, multipath: true, cfo_max: 0.005, phase_offset: true },
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const snrCount = cfg.snr_max >= cfg.snr_min ? Math.floor((cfg.snr_max - cfg.snr_min) / Math.max(cfg.snr_step, 1)) + 1 : 0;
  const total = snrCount * 11 * cfg.frames_per_cell;

  async function go() {
    setBusy(true);
    setError(undefined);
    try {
      onCreated(await pipelineApi.generateDataset(cfg));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  const num = (k: keyof GenerateDatasetRequest, label: string, step = 1) => (
    <div className="space-y-1">
      <Label className="text-[11px]">{label}</Label>
      <Input type="number" step={step} className="h-8 font-mono text-xs" value={cfg[k] as number}
        onChange={(e) => setCfg({ ...cfg, [k]: Number(e.target.value) })} />
    </div>
  );

  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2"><Wand2 className="h-4 w-4 text-primary" /> Generate RF training data</CardTitle>
        <CardDescription>
          Built-in signal simulator for all 11 modulations (pulse shaping, CPM, AM/FM) with multipath fading, frequency/phase/timing
          offsets and AWGN, written in RadioML format. Simulated signals, not over-the-air captures.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          {num("frames_per_cell", "Frames / class×SNR")}
          {num("snr_min", "SNR min (dB)")}
          {num("snr_max", "SNR max (dB)")}
          {num("snr_step", "SNR step")}
          {num("seed", "Seed")}
        </div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
          {(["multipath", "timing_offset", "phase_offset"] as const).map((k) => (
            <label key={k} className="flex items-center gap-2">
              <Switch checked={cfg.channel[k]} onCheckedChange={(v) => setCfg({ ...cfg, channel: { ...cfg.channel, [k]: v } })} />
              {k.replace("_", " ")}
            </label>
          ))}
          <label className="flex items-center gap-2">
            CFO max
            <Input type="number" step="0.001" className="h-7 w-20 font-mono text-xs" value={cfg.channel.cfo_max}
              onChange={(e) => setCfg({ ...cfg, channel: { ...cfg.channel, cfo_max: Number(e.target.value) } })} />
            cycles/sample
          </label>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-xs text-muted-foreground">
            {total.toLocaleString()} frames · {snrCount} SNR levels · ≈{formatBytes(total * 1024)}
          </span>
          <Button size="sm" onClick={() => void go()} disabled={busy || disabled || total <= 0}>
            {busy ? <Loader2 className="animate-spin" /> : <Radio />} Generate dataset
          </Button>
        </div>
        {error && <p className="text-xs text-destructive">{error}</p>}
      </CardContent>
    </Card>
  );
}

function UploadCard({ onUploaded, disabled }: { onUploaded: (d: Dataset) => void; disabled: boolean }) {
  const spec = useApi(pipelineApi.uploadSpec);
  const ref = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File>();
  const [progress, setProgress] = useState<number>();
  const [error, setError] = useState<string>();
  const abort = useRef<() => void>();
  const exts = spec.data?.extensions ?? [".tar.bz2", ".pkl"];
  const max = spec.data?.max_bytes ?? 2 * 1024 ** 3;

  async function upload(f: File | undefined) {
    if (!f || progress !== undefined) return;
    setFile(f);
    const n = f.name.toLowerCase();
    const err = !exts.some((e) => n.endsWith(e)) ? `Unsupported format. Accepted: ${exts.join(", ")}`
      : f.size === 0 ? "File is empty" : f.size > max ? `File exceeds ${formatBytes(max)}` : undefined;
    setError(err);
    if (err) return;
    setProgress(0);
    const job = uploadDataset(f, setProgress);
    abort.current = job.abort;
    try {
      onUploaded(await job.promise);
      setFile(undefined);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setProgress(undefined);
    }
  }

  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2"><Upload className="h-4 w-4 text-primary" /> Upload RadioML 2016.10a</CardTitle>
        <CardDescription>
          <span className="font-mono">{exts.join(", ")}</span> · up to {formatBytes(max)} · from DeepSig (registration required)
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <button type="button" disabled={disabled || progress !== undefined} onClick={() => ref.current?.click()}
          onDragOver={(e: DragEvent) => e.preventDefault()}
          onDrop={(e: DragEvent) => { e.preventDefault(); void upload(e.dataTransfer.files?.[0]); }}
          className="flex w-full flex-col items-center gap-1 rounded-md border border-dashed bg-muted/50 px-4 py-6 text-center hover:border-primary/50 hover:bg-accent/40 disabled:opacity-60">
          <FileUp className="h-5 w-5 text-muted-foreground" />
          <span className="text-xs font-medium">{file ? file.name : "Drop RML2016.10a_dict.pkl / RML2016.10a.tar.bz2 or click"}</span>
          {file && <span className="text-[11px] text-muted-foreground">{formatBytes(file.size)}</span>}
        </button>
        <input ref={ref} type="file" accept={spec.data?.accept ?? ".tar.bz2,.pkl"} className="hidden" onChange={(e) => void upload(e.target.files?.[0] ?? undefined)} />
        {progress !== undefined && (
          <div className="space-y-1">
            <div className="h-1.5 overflow-hidden rounded-full bg-muted"><div className="h-full bg-signal" style={{ width: `${progress * 100}%` }} /></div>
            <div className="flex justify-between text-[11px] text-muted-foreground">
              <span>{progress < 1 ? "Uploading…" : "Validating…"} {Math.round(progress * 100)}%</span>
              <button type="button" className="hover:underline" onClick={() => abort.current?.()}>cancel</button>
            </div>
          </div>
        )}
        {error && <p className="flex gap-1.5 text-xs text-destructive"><CircleAlert className="h-3.5 w-3.5 shrink-0" /> {error}</p>}
      </CardContent>
    </Card>
  );
}

/** Step 1: build the training data (generate / upload / combine) and choose the dataset to train on. */
export function StepData({
  datasets, loading, refetch, selectedId, onSelect, locked,
}: {
  datasets: Dataset[];
  loading: boolean;
  refetch: () => void;
  selectedId?: number;
  onSelect: (id: number) => void;
  locked: boolean;
}) {
  const [checked, setChecked] = useState<number[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const ready = datasets.filter((d) => d.status === "ready");
  const combinable = checked.filter((id) => ready.some((d) => d.id === id));

  async function act(fn: () => Promise<unknown>) {
    setBusy(true);
    setError(undefined);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      refetch();
    }
  }
  const created = (d: Dataset) => { refetch(); onSelect(d.id); };

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-5">
        <div className="xl:col-span-3"><GenerateCard onCreated={created} disabled={locked} /></div>
        <div className="xl:col-span-2"><UploadCard onUploaded={created} disabled={locked} /></div>
      </div>

      <Card>
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 space-y-0 pb-3">
          <div className="space-y-1">
            <CardTitle className="flex items-center gap-2"><Database className="h-4 w-4 text-primary" /> Training datasets</CardTitle>
            <CardDescription>Select (●) the dataset to train on. Tick (☑) two or more ingested datasets to merge them into a larger one.</CardDescription>
          </div>
          <Button size="sm" variant="outline" disabled={busy || locked || combinable.length < 2}
            onClick={() => void act(async () => { const d = await pipelineApi.combineDatasets(combinable); setChecked([]); created(d); })}>
            <Combine /> Combine {combinable.length >= 2 ? `(${combinable.length})` : "selected"}
          </Button>
        </CardHeader>
        <CardContent>
          {loading && !datasets.length ? (
            <Skeleton className="h-24 w-full" />
          ) : !datasets.length ? (
            <EmptyState icon={Database} title="No training data yet" description="Generate a synthetic RF dataset or upload RadioML 2016.10a above." />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-8">Train</TableHead>
                  <TableHead className="w-8">Merge</TableHead>
                  <TableHead>Dataset</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Frames</TableHead>
                  <TableHead>SNR (dB)</TableHead>
                  <TableHead className="w-10" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {datasets.map((d) => (
                  <TableRow key={d.id} className={cn(d.id === selectedId && "bg-accent/60")}>
                    <TableCell>
                      <input type="radio" name="train-ds" checked={d.id === selectedId} disabled={locked || ["generating", "error"].includes(d.status)}
                        onChange={() => onSelect(d.id)} aria-label={`Train on ${d.name}`} />
                    </TableCell>
                    <TableCell>
                      <input type="checkbox" checked={checked.includes(d.id)} disabled={d.status !== "ready" || locked}
                        onChange={(e) => setChecked((c) => (e.target.checked ? [...c, d.id] : c.filter((x) => x !== d.id)))}
                        aria-label={`Merge ${d.name}`} />
                    </TableCell>
                    <TableCell>
                      <p className="text-xs font-medium">{d.name}</p>
                      <p className="max-w-md truncate text-[11px] text-muted-foreground">{d.source ?? d.file_path}</p>
                      {d.status === "error" && d.error_message && <p className="text-[11px] text-destructive">{d.error_message}</p>}
                    </TableCell>
                    <TableCell>
                      <Badge variant={statusVariant[d.status]}>
                        {(d.status === "generating" || d.status === "ingesting") && <Loader2 className="h-3 w-3 animate-spin" />}
                        {d.status === "registered" ? "ready to train" : d.status}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs">{d.num_samples?.toLocaleString() ?? "—"}</TableCell>
                    <TableCell className="font-mono text-xs">{d.snr_min_db === null ? "—" : `${d.snr_min_db} … ${d.snr_max_db}`}</TableCell>
                    <TableCell>
                      <ConfirmDelete label={`Delete ${d.name}`} disabled={locked || ["generating", "ingesting"].includes(d.status)}
                        onConfirm={() => act(() => api.deleteDataset(d.id))} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
          {error && <p className="mt-2 text-xs text-destructive">{error}</p>}
        </CardContent>
      </Card>
    </div>
  );
}
