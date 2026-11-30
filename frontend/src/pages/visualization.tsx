import { ChevronLeft, ChevronRight, Crosshair, Database, FileUp, Loader2, Shuffle, Upload } from "lucide-react";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { Link } from "react-router-dom";

import { ReferenceConstellation } from "@/components/charts/reference-constellation";
import { SignalCharts } from "@/components/charts/signal-charts";
import { EmptyState } from "@/components/common/empty-state";
import { IqExplainer } from "@/components/common/iq-explainer";
import { PageHeader } from "@/components/common/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { formatBytes } from "@/lib/utils";
import type { Normalization, UploadAnalysis } from "@/types/api";

const ALL = "__all__";

const normalizations: { value: Normalization; label: string }[] = [
  { value: "none", label: "None (raw)" },
  { value: "unit_energy", label: "Unit energy" },
  { value: "max_abs", label: "Peak (max |x|)" },
];

function NormalizationSelect({ value, onChange }: { value: Normalization; onChange: (v: Normalization) => void }) {
  return (
    <div className="space-y-2">
      <Label>Normalisation</Label>
      <Select value={value} onValueChange={(v) => onChange(v as Normalization)}>
        <SelectTrigger>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {normalizations.map((n) => (
            <SelectItem key={n.value} value={n.value}>
              {n.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

// ------------------------------------------------------------------ dataset sample browser
function DatasetSampleView() {
  const datasets = useApi(api.listDatasets);
  const ready = (datasets.data ?? []).filter((d) => d.status === "ready");
  const [datasetId, setDatasetId] = useState<number>();
  const [modulation, setModulation] = useState<string>(ALL);
  const [snr, setSnr] = useState<string>(ALL);
  const [splitId, setSplitId] = useState<string>(ALL);
  const [subset, setSubset] = useState<"train" | "val" | "test">("test");
  const [position, setPosition] = useState(0);
  const [normalization, setNormalization] = useState<Normalization>("none");

  useEffect(() => {
    if (datasetId === undefined && ready.length > 0) setDatasetId(ready[0].id);
  }, [ready, datasetId]);

  const enabled = datasetId !== undefined;
  const stats = useApi(() => api.datasetStatistics(datasetId!), { key: datasetId, enabled });
  const splits = useApi(() => api.listSplits(datasetId!), { key: datasetId, enabled });

  const filters = {
    modulation: modulation === ALL ? undefined : modulation,
    snr_db: snr === ALL ? undefined : Number(snr),
    split_id: splitId === ALL ? undefined : Number(splitId),
    subset: splitId === ALL ? undefined : subset,
  };
  const filterKey = JSON.stringify(filters);
  useEffect(() => setPosition(0), [filterKey, datasetId]);

  const selection = useApi(() => api.listSamples(datasetId!, { ...filters, offset: position, limit: 1 }), {
    key: `${datasetId}|${filterKey}|${position}`,
    enabled,
  });
  const ref = selection.data?.items[0];
  const total = selection.data?.total ?? 0;
  const sample = useApi(() => api.analyzeSample(datasetId!, ref!.index, normalization), {
    key: `${datasetId}|${ref?.index}|${normalization}`,
    enabled: enabled && ref !== undefined,
  });

  if (datasets.loading && !datasets.data) return <Skeleton className="h-64 w-full" />;
  if (ready.length === 0) {
    return (
      <EmptyState
        icon={Database}
        title="No ingested dataset"
        description="Place RML2016.10a_dict.pkl in backend/storage/datasets, then register and ingest it in the Dataset Explorer."
        action={
          <Button asChild size="sm">
            <Link to="/datasets">Open Dataset Explorer</Link>
          </Button>
        }
      />
    );
  }

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader className="pb-4">
          <CardTitle>Sample selection</CardTitle>
          <CardDescription>Filter frames by modulation, SNR and split, then step through the matches</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <div className="space-y-2">
              <Label>Dataset</Label>
              <Select value={datasetId ? String(datasetId) : undefined} onValueChange={(v) => setDatasetId(Number(v))}>
                <SelectTrigger>
                  <SelectValue placeholder="Select dataset" />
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
              <Label>Modulation</Label>
              <Select value={modulation} onValueChange={setModulation}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={ALL}>All classes</SelectItem>
                  {stats.data?.classes.map((c) => (
                    <SelectItem key={c} value={c}>
                      {c}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label>SNR</Label>
              <Select value={snr} onValueChange={setSnr}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={ALL}>All SNRs</SelectItem>
                  {stats.data?.snr_values_db.map((s) => (
                    <SelectItem key={s} value={String(s)}>
                      {s} dB
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label>Split</Label>
              <div className="flex gap-2">
                <Select value={splitId} onValueChange={setSplitId}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={ALL}>All frames</SelectItem>
                    {splits.data?.map((s) => (
                      <SelectItem key={s.id} value={String(s.id)}>
                        #{s.id} {s.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                {splitId !== ALL && (
                  <Select value={subset} onValueChange={(v) => setSubset(v as typeof subset)}>
                    <SelectTrigger className="w-24">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="train">train</SelectItem>
                      <SelectItem value="val">val</SelectItem>
                      <SelectItem value="test">test</SelectItem>
                    </SelectContent>
                  </Select>
                )}
              </div>
            </div>
            <NormalizationSelect value={normalization} onChange={setNormalization} />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/20 px-4 py-3">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {ref ? (
                <>
                  <Badge className="font-mono">{ref.modulation}</Badge>
                  <Badge variant="secondary" className="font-mono">
                    {ref.snr_db} dB SNR
                  </Badge>
                  <span className="font-mono text-xs text-muted-foreground">
                    frame #{ref.index} · match {position + 1} of {total.toLocaleString()}
                  </span>
                </>
              ) : (
                <span className="text-xs text-muted-foreground">
                  {selection.loading ? "Searching…" : "No frames match these filters"}
                </span>
              )}
            </div>
            <div className="flex gap-2">
              <Button variant="outline" size="sm" disabled={position <= 0} onClick={() => setPosition((p) => p - 1)}>
                <ChevronLeft /> Prev
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={total <= 1}
                onClick={() => setPosition(Math.floor(Math.random() * total))}
              >
                <Shuffle /> Random
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={position >= total - 1}
                onClick={() => setPosition((p) => p + 1)}
              >
                Next <ChevronRight />
              </Button>
            </div>
          </div>
          {selection.error && <p className="text-xs text-destructive">{selection.error.message}</p>}
        </CardContent>
      </Card>

      {sample.error && <p className="text-sm text-destructive">{sample.error.message}</p>}
      {sample.data ? (
        <div className={sample.loading ? "opacity-60 transition-opacity" : "transition-opacity"}>
          <SignalCharts analysis={sample.data.analysis} />
        </div>
      ) : (
        ref && <Skeleton className="h-[640px] w-full" />
      )}
    </div>
  );
}

// ------------------------------------------------------------------ upload
function UploadView() {
  const format = useApi(api.uploadFormat);
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File>();
  const [normalization, setNormalization] = useState<Normalization>("none");
  const [result, setResult] = useState<UploadAnalysis>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  async function analyze(f: File, norm: Normalization) {
    setBusy(true);
    setError(undefined);
    try {
      setResult(await api.analyzeUpload(f, norm));
    } catch (err) {
      setResult(undefined);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function onPick(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    void analyze(f, normalization);
  }

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Upload an I/Q signal</CardTitle>
            <CardDescription>The file is validated and analysed on the server. It is not stored.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="flex w-full flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed bg-muted/20 px-4 py-8 text-center transition-colors hover:border-primary/50 hover:bg-primary/5"
            >
              {busy ? <Loader2 className="h-7 w-7 animate-spin text-primary" /> : <FileUp className="h-7 w-7 text-muted-foreground" />}
              <p className="text-sm font-medium">{file ? file.name : "Choose a .npy or .csv file"}</p>
              <p className="text-xs text-muted-foreground">
                {file ? formatBytes(file.size) : "Click to browse"}
              </p>
            </button>
            <Input ref={inputRef} type="file" accept=".npy,.csv" className="hidden" onChange={onPick} />
            <div className="grid gap-4 sm:grid-cols-2">
              <NormalizationSelect
                value={normalization}
                onChange={(v) => {
                  setNormalization(v);
                  if (file) void analyze(file, v);
                }}
              />
              {result && (
                <div className="space-y-2">
                  <Label>Detected layout</Label>
                  <div className="flex h-9 items-center gap-2">
                    <Badge variant="success">valid</Badge>
                    <span className="font-mono text-xs">{result.layout}</span>
                  </div>
                </div>
              )}
            </div>
            {error && (
              <div className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                {error}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Upload className="h-4 w-4 text-primary" /> Accepted format
            </CardTitle>
            <CardDescription>Validated by the backend on every upload</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {format.data ? (
              <>
                {Object.entries(format.data.layouts).map(([ext, layouts]) => (
                  <div key={ext}>
                    <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-primary">{ext}</code>
                    <ul className="mt-1.5 list-disc space-y-1 pl-5 text-muted-foreground">
                      {layouts.map((l) => (
                        <li key={l}>{l}</li>
                      ))}
                    </ul>
                  </div>
                ))}
                <ul className="list-disc space-y-1 border-t pt-3 pl-5 text-muted-foreground">
                  <li>
                    {format.data.min_samples} to {format.data.max_samples} samples, up to{" "}
                    {formatBytes(format.data.max_bytes)}
                  </li>
                  {format.data.notes.map((n) => (
                    <li key={n}>{n}</li>
                  ))}
                </ul>
              </>
            ) : format.error ? (
              <p className="text-destructive">{format.error.message}</p>
            ) : (
              <Skeleton className="h-32 w-full" />
            )}
          </CardContent>
        </Card>
      </div>

      {result && <SignalCharts analysis={result.analysis} />}
    </div>
  );
}

// ------------------------------------------------------------------ page
export default function VisualizationPage() {
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Analysis"
        title="Signal Visualization"
        description="Inspect RF frames as I/Q waveforms, constellations, power spectra and spectrograms."
      />

      <Tabs defaultValue="dataset">
        <TabsList className="h-auto flex-wrap justify-start">
          <TabsTrigger value="dataset">
            <Database /> Dataset sample
          </TabsTrigger>
          <TabsTrigger value="upload">
            <Upload /> Upload file
          </TabsTrigger>
          <TabsTrigger value="reference">
            <Crosshair /> Ideal reference
          </TabsTrigger>
        </TabsList>

        <TabsContent value="dataset">
          <DatasetSampleView />
        </TabsContent>
        <TabsContent value="upload">
          <UploadView />
        </TabsContent>
        <TabsContent value="reference">
          <ReferenceConstellation />
        </TabsContent>
      </Tabs>

      <IqExplainer />
    </div>
  );
}
