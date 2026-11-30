import { CircleAlert, Eye, FileUp, Library, Loader2, Lock, Play, Plus, RotateCcw, Wand2 } from "lucide-react";
import { useEffect, useRef, useState, type DragEvent } from "react";

import { CompletionModal } from "@/components/analyzer/completion-modal";
import { PipelineStepper, type PipelineStage } from "@/components/analyzer/pipeline-stepper";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useApi } from "@/hooks/use-api";
import { runAnalysis, type AnalysisResult } from "@/lib/analysis";
import { api } from "@/lib/api";
import { pipelineApi } from "@/lib/pipeline";
import { cn, formatBytes } from "@/lib/utils";
import type { ModelRecord } from "@/types/api";
import { AnalysisResults } from "./analysis-results";

const STAGES = [
  ["upload", "Upload & Validation"], ["preprocessing", "Signal Preprocessing"], ["visualization", "Signal Visualization"],
  ["classification", "Modulation Classification"], ["uncertainty", "Confidence & Uncertainty"],
  ["reliability", "Reliability Evaluation"], ["storage", "Result Generation & Storage"],
] as const;
const fresh = (): PipelineStage[] => STAGES.map(([key, label]) => ({ key, label, status: "pending" }));
const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

type Phase = "running" | "failed" | "completed";
interface AnalysisRunState {
  key: number;
  fileName: string;
  file: File;
  known?: { cls: string; snr: number };
  modelId: number;
  segment: boolean;
  mc: boolean;
  phase: Phase;
  stages: PipelineStage[];
  progress: number;
  failure?: { label?: string; message: string };
  result?: AnalysisResult;
  elapsed?: number;
}

export function StepAnalyze({
  trained, modelId, onModelChange, tfAvailable,
}: {
  trained: ModelRecord[];
  modelId?: number;
  onModelChange: (id: number) => void;
  tfAvailable: boolean;
}) {
  const settings = useApi(api.getSettings);
  const library = useApi(pipelineApi.sampleLibrary);
  const [tab, setTab] = useState<"upload" | "library">("upload");
  const [file, setFile] = useState<File>();
  const [known, setKnown] = useState<{ cls: string; snr: number } | undefined>();
  const [group, setGroup] = useState<string>();
  const [libFile, setLibFile] = useState<string>();
  const [segment, setSegment] = useState(false);
  const [useMc, setUseMc] = useState(false);
  const [genBusy, setGenBusy] = useState(false);
  const [inputError, setInputError] = useState<string>();
  const fileRef = useRef<HTMLInputElement>(null);

  // several analysis runs can execute at the same time; each keeps its own state
  const [runs, setRuns] = useState<AnalysisRunState[]>([]);
  const [selected, setSelected] = useState<number>();
  const [modalKey, setModalKey] = useState<number>();
  const [showResults, setShowResults] = useState<number>();
  const nextKey = useRef(1);
  const aborts = useRef<Map<number, AbortController>>(new Map());
  useEffect(() => () => aborts.current.forEach((c) => c.abort()), []);
  useEffect(() => { if (settings.data) setSegment(settings.data.segment_long_signals); }, [settings.data?.segment_long_signals]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!group && library.data?.length) setGroup(library.data[0].group); }, [library.data, group]);

  const locked = trained.length === 0;
  const model = trained.find((m) => m.id === modelId);
  const groupData = library.data?.find((g) => g.group === group);
  const active = runs.filter((r) => r.phase === "running").length;
  const current = runs.find((r) => r.key === selected);
  const update = (key: number, f: (r: AnalysisRunState) => AnalysisRunState) =>
    setRuns((rs) => rs.map((r) => (r.key === key ? f(r) : r)));

  function pick(f: File | undefined, k?: { cls: string; snr: number }) {
    if (!f) return;
    setFile(f);
    setKnown(k);
    setInputError(undefined);
  }
  async function pickLibrary(name: string) {
    setLibFile(name);
    const meta = groupData?.files.find((x) => x.file === name);
    try {
      pick(await pipelineApi.sampleFile(group!, name), meta ? { cls: meta.true_class, snr: meta.snr_db } : undefined);
    } catch (e) {
      setInputError(e instanceof Error ? e.message : String(e));
    }
  }
  async function generateInputs() {
    setGenBusy(true);
    try {
      const r = await pipelineApi.generateInputs({ per_cell: 1, snrs: [-10, 0, 10, 18], seed: Math.floor(Math.random() * 1e6) });
      library.refetch();
      setGroup(r.group);
      setLibFile(undefined);
    } catch (e) {
      setInputError(e instanceof Error ? e.message : String(e));
    } finally {
      setGenBusy(false);
    }
  }

  async function launch(src: Pick<AnalysisRunState, "file" | "known" | "modelId" | "segment" | "mc">) {
    const key = nextKey.current++;
    const ctrl = new AbortController();
    aborts.current.set(key, ctrl);
    setRuns((rs) => [{ key, fileName: src.file.name, ...src, phase: "running", stages: fresh(), progress: 0 }, ...rs]);
    setSelected(key);
    setShowResults(undefined);
    const t0 = performance.now();
    try {
      await runAnalysis({ kind: "upload", file: src.file }, {
        modelId: src.modelId, segment: src.segment,
        mcPasses: src.mc ? Math.max(2, settings.data?.mc_dropout_passes ?? 30) : 0,
        normalization: settings.data?.analysis_normalization ?? "none",
      }, {
        onStage: (e) => update(key, (r) => ({
          ...r, progress: e.progress,
          stages: r.stages.map((s, i) => (i === e.index ? { ...s, status: e.status, durationMs: e.duration_ms, error: e.error } : s)),
        })),
        onError: (e) => update(key, (r) => ({ ...r, phase: "failed", failure: { label: e.label, message: e.message } })),
        onComplete: (res) => {
          update(key, (r) => ({ ...r, phase: "completed", result: res, progress: 100, elapsed: performance.now() - t0 }));
          setSelected((cur) => { if (cur === key) setModalKey(key); return cur; });
        },
      }, ctrl.signal);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      update(key, (r) => ({ ...r, phase: "failed", failure: { message: e instanceof Error ? e.message : String(e) },
        stages: r.stages.map((s) => (s.status === "processing" ? { ...s, status: "failed" } : s)) }));
    } finally {
      aborts.current.delete(key);
    }
  }
  function start() {
    if (!file || !model) return;
    void launch({ file, known, modelId: model.id, segment, mc: useMc });
  }
  function view(key: number) {
    setModalKey(undefined);
    setSelected(key);
    setShowResults(key);
    requestAnimationFrame(() => document.getElementById("analysis-results")?.scrollIntoView({ behavior: "smooth" }));
  }

  if (locked) {
    return (
      <Card className="border-dashed">
        <CardContent className="flex flex-col items-center gap-2 py-10 text-center">
          <Lock className="h-6 w-6 text-muted-foreground" />
          <p className="text-sm font-medium">Train a model first</p>
          <p className="max-w-md text-xs text-muted-foreground">Signal analysis becomes available once step 2 has produced at least one trained model.</p>
        </CardContent>
      </Card>
    );
  }

  const modalRun = runs.find((r) => r.key === modalKey && r.result);
  const resultsRun = runs.find((r) => r.key === showResults && r.result);

  return (
    <div className="space-y-5">
      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="pb-3">
            <CardTitle>Input signal</CardTitle>
            <CardDescription>.npy (2,N) / (N,2) / complex (N,) or .csv with I,Q columns · 128 samples per frame</CardDescription>
          </CardHeader>
          <CardContent>
            <Tabs value={tab} onValueChange={(v) => setTab(v as typeof tab)}>
              <TabsList>
                <TabsTrigger value="upload"><FileUp /> Upload file</TabsTrigger>
                <TabsTrigger value="library"><Library /> Input library</TabsTrigger>
              </TabsList>
              <TabsContent value="upload">
                <button type="button" onClick={() => fileRef.current?.click()}
                  onDragOver={(e: DragEvent) => e.preventDefault()}
                  onDrop={(e: DragEvent) => { e.preventDefault(); pick(e.dataTransfer.files?.[0]); }}
                  className="flex w-full flex-col items-center gap-1.5 rounded-md border border-dashed bg-muted/50 px-4 py-8 text-center hover:border-primary/50 hover:bg-accent/40">
                  <FileUp className="h-6 w-6 text-muted-foreground" />
                  <span className="text-sm font-medium">{file ? file.name : "Drop an I/Q signal file here or click to browse"}</span>
                  <span className="text-xs text-muted-foreground">{file ? formatBytes(file.size) : ".npy or .csv · up to 5 MB"}</span>
                </button>
                <input ref={fileRef} type="file" accept=".npy,.csv" className="hidden" onChange={(e) => { pick(e.target.files?.[0] ?? undefined); e.target.value = ""; }} />
              </TabsContent>
              <TabsContent value="library" className="space-y-3">
                <div className="flex flex-wrap items-end gap-3">
                  <div className="min-w-56 flex-1 space-y-1.5">
                    <Label className="text-xs">Collection</Label>
                    <Select value={group} onValueChange={(v) => { setGroup(v); setLibFile(undefined); }} disabled={!library.data?.length}>
                      <SelectTrigger className="h-8 text-xs"><SelectValue placeholder="No input collections yet" /></SelectTrigger>
                      <SelectContent>
                        {library.data?.map((g) => <SelectItem key={g.group} value={g.group}>{g.source} · {g.group} ({g.count})</SelectItem>)}
                      </SelectContent>
                    </Select>
                  </div>
                  <Button size="sm" variant="outline" disabled={genBusy} onClick={() => void generateInputs()}>
                    {genBusy ? <Loader2 className="animate-spin" /> : <Wand2 />} Generate new inputs
                  </Button>
                </div>
                {groupData ? (
                  <div className="max-h-52 overflow-y-auto rounded-md border scrollbar-thin">
                    {groupData.files.map((f) => (
                      <button key={f.file} type="button" onClick={() => void pickLibrary(f.file)}
                        className={cn("flex w-full items-center justify-between border-b px-3 py-1.5 text-left text-xs last:border-0 hover:bg-accent/50", libFile === f.file && "bg-accent")}>
                        <span className="truncate font-mono">{f.file}</span>
                        <span className="shrink-0 text-muted-foreground">{f.snr_db} dB</span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-muted-foreground">Held-out test frames appear here after a training run; or generate new input signals.</p>
                )}
              </TabsContent>
            </Tabs>
            {inputError && <p className="mt-2 text-xs text-destructive">{inputError}</p>}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3"><CardTitle>Model & run</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1.5">
              <Label className="text-xs">Trained model (required)</Label>
              <Select value={modelId ? String(modelId) : undefined} onValueChange={(v) => onModelChange(Number(v))}>
                <SelectTrigger className={cn("h-8 text-xs", !model && "border-warning")}><SelectValue placeholder="Select a trained model…" /></SelectTrigger>
                <SelectContent>
                  {trained.map((m) => <SelectItem key={m.id} value={String(m.id)}>#{m.id} · test acc {pct(m.summary?.test_accuracy)} · {m.name}</SelectItem>)}
                </SelectContent>
              </Select>
            </div>
            <dl className="space-y-1 text-xs">
              <div className="flex justify-between border-b py-1"><dt className="text-muted-foreground">Input</dt><dd className="truncate pl-2 font-mono">{file?.name ?? "—"}</dd></div>
              <div className="flex justify-between border-b py-1"><dt className="text-muted-foreground">Known label</dt><dd className="font-mono">{known ? `${known.cls} · ${known.snr} dB` : "unknown"}</dd></div>
            </dl>
            <label className="flex items-center justify-between text-xs">Segment long signals <Switch checked={segment} onCheckedChange={setSegment} /></label>
            <label className="flex items-center justify-between text-xs">MC-dropout uncertainty <Switch checked={useMc} onCheckedChange={setUseMc} /></label>
            <Button className="w-full" size="lg" disabled={!file || !model || !tfAvailable} onClick={start}>
              {active ? <Plus /> : <Play />} {active ? "RUN ANOTHER ANALYSIS" : "RUN ANALYSIS"}
            </Button>
            {active > 0 && <p className="text-center text-[11px] text-muted-foreground">{active} analysis run(s) in progress</p>}
            {!model && <p className="text-center text-[11px] text-warning">Select the trained model to use.</p>}
            {model && !file && <p className="text-center text-[11px] text-muted-foreground">Upload or choose an input signal.</p>}
          </CardContent>
        </Card>
      </div>

      {runs.length > 1 && (
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Analysis runs">
          {runs.map((r) => (
            <button key={r.key} type="button" role="tab" aria-selected={r.key === selected}
              onClick={() => { setSelected(r.key); if (showResults !== undefined && r.result) setShowResults(r.key); }}
              className={cn("flex items-center gap-2 rounded-md border bg-card px-3 py-1.5 text-xs", r.key === selected ? "border-primary ring-1 ring-primary" : "hover:border-primary/40")}>
              {r.phase === "running" ? <Loader2 className="h-3 w-3 animate-spin text-signal" /> : (
                <span className={cn("h-2 w-2 rounded-full", r.phase === "completed" ? "bg-success" : "bg-destructive")} />
              )}
              <span className="font-mono">#{r.key}</span>
              <span className="max-w-40 truncate">{r.fileName}</span>
              <span className="font-mono text-muted-foreground">{r.result ? r.result.prediction.predicted_class : `${r.progress}%`}</span>
            </button>
          ))}
        </div>
      )}

      <Card>
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 space-y-0 border-b px-5 py-3">
          <div className="min-w-0">
            <p className="eyebrow">Analysis pipeline{current ? ` · run #${current.key} · ${current.fileName} · model #${current.modelId}` : ""}</p>
            <p className="text-sm font-medium">
              {!current && "Ready"}
              {current?.phase === "running" && (current.stages.find((s) => s.status === "processing")?.label ?? "Starting…")}
              {current?.phase === "completed" && "All stages completed"}
              {current?.phase === "failed" && `Failed${current.failure?.label ? ` at ${current.failure.label}` : ""}`}
            </p>
          </div>
          <div className="flex items-center gap-3">
            <div className="h-1.5 w-40 overflow-hidden rounded-full bg-muted">
              <div className={cn("h-full transition-[width] duration-500", current?.phase === "failed" ? "bg-destructive" : current?.phase === "completed" ? "bg-success" : "bg-signal")}
                style={{ width: `${current?.progress ?? 0}%` }} />
            </div>
            <span className="w-12 text-right font-mono text-sm font-semibold">{current?.progress ?? 0}%</span>
          </div>
        </CardHeader>
        <CardContent className="space-y-4 px-3 py-5 sm:px-5">
          <PipelineStepper stages={current?.stages ?? fresh()} />
          {current?.phase === "failed" && current.failure && (
            <div className="flex flex-wrap items-start justify-between gap-3 rounded-md border border-destructive/30 bg-destructive/5 px-4 py-3">
              <p className="flex items-start gap-2 text-xs"><CircleAlert className="mt-0.5 h-4 w-4 shrink-0 text-destructive" />
                <span><b className="text-destructive">{current.failure.label ?? "Analysis"} failed.</b> {current.failure.message}</span></p>
              <Button size="sm" variant="outline" onClick={() => void launch(current)}><RotateCcw /> Retry</Button>
            </div>
          )}
          {current?.phase === "completed" && current.result && (
            <div className="flex flex-wrap items-center justify-between gap-3">
              {current.known ? (
                <p className="text-xs">
                  Known label <b className="font-mono">{current.known.cls}</b> → predicted <b className="font-mono">{current.result.prediction.predicted_class}</b>{" "}
                  <Badge variant={current.known.cls === current.result.prediction.predicted_class ? "success" : "destructive"}>
                    {current.known.cls === current.result.prediction.predicted_class ? "correct" : "incorrect"}
                  </Badge>
                </p>
              ) : <span />}
              {showResults !== current.key && <Button size="sm" variant="outline" onClick={() => view(current.key)}><Eye /> View results</Button>}
            </div>
          )}
        </CardContent>
      </Card>

      {resultsRun?.result && <AnalysisResults result={resultsRun.result} />}
      {modalRun?.result && (
        <CompletionModal open runId={modalRun.result.run_id} predicted={modalRun.result.prediction.predicted_class}
          confidence={modalRun.result.reliability.calibrated_confidence ?? modalRun.result.prediction.confidence}
          level={modalRun.result.reliability.level === "unavailable" ? "not assessed" : modalRun.result.reliability.level}
          totalMs={modalRun.elapsed ?? 0} onViewResults={() => view(modalRun.key)} onClose={() => setModalKey(undefined)} />
      )}
    </div>
  );
}
