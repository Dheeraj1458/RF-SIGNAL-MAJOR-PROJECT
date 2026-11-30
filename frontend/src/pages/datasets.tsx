import { Database, FileArchive, FolderOpen, Loader2, Play, Plus, RefreshCw } from "lucide-react";
import { ConfirmDelete } from "@/components/common/confirm-delete";
import { useEffect, useState } from "react";

import { SamplePreview, SupportedClasses } from "@/components/datasets/dataset-extras";
import { DatasetStats } from "@/components/datasets/dataset-stats";
import { SplitsPanel } from "@/components/datasets/splits-panel";
import { EmptyState } from "@/components/common/empty-state";
import { PageHeader } from "@/components/common/page-header";
import { Badge, type BadgeProps } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn, formatBytes, formatDate } from "@/lib/utils";
import type { Dataset, DatasetFile } from "@/types/api";

const statusVariant: Record<Dataset["status"], BadgeProps["variant"]> = {
  generating: "warning",
  registered: "secondary",
  ingesting: "warning",
  ready: "success",
  error: "destructive",
};

const dash = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toLocaleString());

function FileRow({ file, onRegistered }: { file: DatasetFile; onRegistered: () => void }) {
  const [name, setName] = useState(file.name.replace(/\.[^.]+$/, ""));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const ingestable = file.extension === ".pkl";

  async function register() {
    setBusy(true);
    setError(undefined);
    try {
      const ds = await api.createDataset({ name: name.trim(), file_path: file.name, source: "local file" });
      if (ingestable) await api.ingestDataset(ds.id);
      onRegistered();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-2 rounded-lg border bg-muted/20 p-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <FileArchive className="h-4 w-4 shrink-0 text-primary" />
          <span className="truncate font-mono text-xs">{file.name}</span>
        </div>
        <span className="shrink-0 font-mono text-[11px] text-muted-foreground">{formatBytes(file.size_bytes)}</span>
      </div>
      {file.registered ? (
        <Badge variant="secondary">registered</Badge>
      ) : (
        <div className="flex gap-2">
          <Input value={name} onChange={(e) => setName(e.target.value)} className="h-8 text-xs" maxLength={120} aria-label="Dataset name" />
          <Button size="sm" disabled={busy || !name.trim()} onClick={() => void register()}>
            {busy ? <Loader2 className="animate-spin" /> : <Plus />}
            {ingestable ? "Register & ingest" : "Register"}
          </Button>
        </div>
      )}
      {!ingestable && !file.registered && (
        <p className="text-[11px] text-muted-foreground">Only RadioML 2016.10a .pkl files can be ingested in this stage.</p>
      )}
      {error && <p className="text-[11px] text-destructive">{error}</p>}
    </div>
  );
}

export default function DatasetsPage() {
  const [pollMs, setPollMs] = useState<number>();
  const datasets = useApi(api.listDatasets, { pollMs });
  const files = useApi(api.listDatasetFiles);
  const [selectedId, setSelectedId] = useState<number>();
  const [actionError, setActionError] = useState<string>();

  const list = datasets.data ?? [];
  const anyIngesting = list.some((d) => d.status === "ingesting");
  useEffect(() => setPollMs(anyIngesting ? 2000 : undefined), [anyIngesting]);

  useEffect(() => {
    if (selectedId === undefined || !list.some((d) => d.id === selectedId)) {
      setSelectedId(list.find((d) => d.status === "ready")?.id ?? list[0]?.id);
    }
  }, [list, selectedId]);

  const selected = list.find((d) => d.id === selectedId);
  const stats = useApi(() => api.datasetStatistics(selected!.id), {
    key: `${selected?.id}|${selected?.status}|${selected?.ingested_at}`,
    enabled: selected?.status === "ready",
  });

  function refreshAll() {
    datasets.refetch();
    files.refetch();
  }

  async function act(fn: () => Promise<unknown>) {
    setActionError(undefined);
    try {
      await fn();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      refreshAll();
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Data & System"
        title="Dataset Explorer"
        description="Ingest RadioML 2016.10a, inspect its structure and statistics, and create leakage-checked splits."
        actions={
          <Button variant="outline" size="sm" onClick={refreshAll}>
            <RefreshCw className={cn(datasets.loading && "animate-spin")} /> Refresh
          </Button>
        }
      />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Datasets</CardTitle>
            <CardDescription>Records in SQLite; statistics are filled in by ingestion</CardDescription>
          </CardHeader>
          <CardContent>
            {datasets.loading && !datasets.data ? (
              <Skeleton className="h-24 w-full" />
            ) : datasets.error ? (
              <EmptyState icon={Database} title="Could not load datasets" description={datasets.error.message} />
            ) : list.length > 0 ? (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Name</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="text-right">Frames</TableHead>
                    <TableHead className="text-right">Classes</TableHead>
                    <TableHead>SNR (dB)</TableHead>
                    <TableHead className="w-24" />
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {list.map((d) => (
                    <TableRow
                      key={d.id}
                      onClick={() => setSelectedId(d.id)}
                      className={cn("cursor-pointer", d.id === selectedId && "bg-primary/5")}
                    >
                      <TableCell>
                        <p className="font-medium">{d.name}</p>
                        <p className="font-mono text-[11px] text-muted-foreground">
                          {d.file_path ?? "no file"} · {formatDate(d.created_at)}
                        </p>
                        {d.status === "error" && d.error_message && (
                          <p className="mt-1 max-w-md text-[11px] text-destructive">{d.error_message}</p>
                        )}
                      </TableCell>
                      <TableCell>
                        <Badge variant={statusVariant[d.status]}>
                          {d.status === "ingesting" && <Loader2 className="h-3 w-3 animate-spin" />}
                          {d.status}
                        </Badge>
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs">{dash(d.num_samples)}</TableCell>
                      <TableCell className="text-right font-mono text-xs">{dash(d.num_classes)}</TableCell>
                      <TableCell className="font-mono text-xs">
                        {d.snr_min_db === null ? "—" : `${d.snr_min_db} … ${d.snr_max_db}`}
                      </TableCell>
                      <TableCell>
                        <div className="flex justify-end gap-1" onClick={(e) => e.stopPropagation()}>
                          {d.file_format === "pkl" && d.status !== "ingesting" && d.status !== "generating" && (
                            <Button
                              variant="ghost"
                              size="icon"
                              className="h-8 w-8"
                              title={d.status === "ready" ? "Re-ingest" : "Ingest"}
                              aria-label={`Ingest ${d.name}`}
                              onClick={() => void act(() => api.ingestDataset(d.id))}
                            >
                              <Play />
                            </Button>
                          )}
                          <ConfirmDelete label={`Delete ${d.name}`} disabled={d.status === "ingesting" || d.status === "generating"}
                            onConfirm={() => act(() => api.deleteDataset(d.id))} />
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : (
              <EmptyState
                icon={Database}
                title="No datasets registered"
                description="Place RML2016.10a_dict.pkl in backend/storage/datasets and register it from the panel on the right."
              />
            )}
            {actionError && <p className="mt-3 text-xs text-destructive">{actionError}</p>}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FolderOpen className="h-4 w-4 text-primary" /> Files in storage
            </CardTitle>
            <CardDescription>
              <code className="font-mono text-xs">backend/storage/datasets/</code>
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {files.loading && !files.data ? (
              <Skeleton className="h-16 w-full" />
            ) : files.data && files.data.length > 0 ? (
              files.data.map((f) => <FileRow key={f.name} file={f} onRegistered={refreshAll} />)
            ) : (
              <p className="text-xs leading-relaxed text-muted-foreground">
                No dataset files found. Download <span className="font-mono">RML2016.10a.tar.bz2</span> from DeepSig,
                extract <span className="font-mono">RML2016.10a_dict.pkl</span> into this folder, then press Refresh.
              </p>
            )}
          </CardContent>
        </Card>
      </div>

      {selected && selected.status === "ready" && (
        <>
          <div className="flex items-center gap-2">
            <h2 className="text-lg font-semibold tracking-tight">{selected.name}</h2>
            <Badge variant="success">ready</Badge>
          </div>
          {stats.data ? (
            <div className="space-y-6">
              <DatasetStats stats={stats.data} />
              <div className="space-y-3">
                <p className="eyebrow">Sample I/Q visualization</p>
                <SamplePreview datasetId={selected.id} stats={stats.data} />
              </div>
              <SupportedClasses stats={stats.data} />
            </div>
          ) : stats.error ? (
            <p className="text-sm text-destructive">{stats.error.message}</p>
          ) : (
            <Skeleton className="h-96 w-full" />
          )}
          <SplitsPanel datasetId={selected.id} />
        </>
      )}
      {selected && selected.status === "ingesting" && (
        <EmptyState
          icon={Loader2}
          title={`Ingesting ${selected.name}…`}
          description="Loading the pickle, validating every entry, computing statistics and caching arrays. This can take a minute for the full 2016.10a file."
        />
      )}
    </div>
  );
}
