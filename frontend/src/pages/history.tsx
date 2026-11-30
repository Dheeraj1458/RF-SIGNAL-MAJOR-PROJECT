import { ArrowDown, ArrowUp, Download, Eye, History, Loader2, RefreshCw, Search, Trash2 } from "lucide-react";
import { ConfirmDelete } from "@/components/common/confirm-delete";
import { useEffect, useState } from "react";

import { EmptyState } from "@/components/common/empty-state";
import { PageHeader } from "@/components/common/page-header";
import { StatCard } from "@/components/common/stat-card";
import { RunDetailPanel } from "@/components/history/run-detail";
import { RunDownload } from "@/components/history/run-download";
import { levelStyle } from "@/components/reliability/reliability-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api, type HistoryQuery } from "@/lib/api";
import { cn, formatDate } from "@/lib/utils";
import type { ReliabilityLevel } from "@/types/api";

const ALL = "__all__";
const PAGE_SIZES = [10, 25, 50, 100];
const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);
const runLabel = (id: number) => `RUN-${String(id).padStart(6, "0")}`;

function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = window.setTimeout(() => setV(value), ms);
    return () => window.clearTimeout(t);
  }, [value, ms]);
  return v;
}

export default function HistoryPage() {
  const models = useApi(api.listModels);
  const classes = useApi(api.modulationClasses);
  const [search, setSearch] = useState("");
  const q = useDebounced(search.trim());
  const [modelId, setModelId] = useState(ALL);
  const [modulation, setModulation] = useState(ALL);
  const [level, setLevel] = useState(ALL);
  const [source, setSource] = useState(ALL);
  const [sort, setSort] = useState<"date" | "confidence">("date");
  const [order, setOrder] = useState<"asc" | "desc">("desc");
  const [pageSize, setPageSize] = useState(25);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<number>();
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState<string>();
  const [confirmClear, setConfirmClear] = useState(false);

  const filters: HistoryQuery = {
    model_id: modelId === ALL ? undefined : Number(modelId),
    modulation: modulation === ALL ? undefined : modulation,
    level: level === ALL ? undefined : level,
    source: source === ALL ? undefined : source,
    q: q || undefined,
  };
  const key = JSON.stringify({ ...filters, sort, order, pageSize });
  useEffect(() => setOffset(0), [key]);
  const page = useApi(() => api.listPredictions({ ...filters, sort, order, offset, limit: pageSize }), {
    key: `${key}|${offset}`,
  });
  const summary = useApi(() => api.predictionSummary(filters.model_id), { key: `${modelId}|${page.data?.total}` });

  async function run(label: string, fn: () => Promise<unknown>) {
    setBusy(label);
    setError(undefined);
    try {
      await fn();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(undefined);
      page.refetch();
      summary.refetch();
    }
  }

  function toggleSort(col: "date" | "confidence") {
    if (sort === col) setOrder((o) => (o === "desc" ? "asc" : "desc"));
    else {
      setSort(col);
      setOrder("desc");
    }
  }

  const SortIcon = ({ col }: { col: "date" | "confidence" }) =>
    sort === col ? order === "desc" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" /> : null;

  const s = summary.data;
  const total = page.data?.total ?? 0;
  const pageNo = Math.floor(offset / pageSize) + 1;
  const pages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Workspace"
        title="Run History"
        description="Every completed classification run, persisted in SQLite with its confidence, uncertainty and reliability. Signal samples themselves are not stored."
        actions={
          <>
            <Button variant="outline" size="sm" onClick={() => page.refetch()}>
              <RefreshCw className={cn(page.loading && "animate-spin")} /> Refresh
            </Button>
            <Button size="sm" disabled={!total || !!busy} onClick={() => void run("csv", () => api.exportPredictionsCsv(filters))}>
              {busy === "csv" ? <Loader2 className="animate-spin" /> : <Download />} Export filtered (CSV)
            </Button>
          </>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Runs" icon={History} value={s ? s.total.toLocaleString() : "—"} loading={summary.loading && !s} />
        <StatCard
          label="Labelled accuracy"
          icon={History}
          value={s && s.labelled ? pct(s.labelled_correct / s.labelled) : "—"}
          hint={s ? `${s.labelled} runs on dataset frames with known labels` : undefined}
          loading={summary.loading && !s}
        />
        <StatCard label="Low reliability" icon={History} tone="destructive" value={s ? (s.by_reliability_level.low ?? 0).toLocaleString() : "—"} hint="Flagged as uncertain" loading={summary.loading && !s} />
        <StatCard label="Not assessed" icon={History} tone="warning" value={s ? (s.by_reliability_level.unavailable ?? 0).toLocaleString() : "—"} hint="Made before calibration" loading={summary.loading && !s} />
      </div>

      {selected !== undefined && <RunDetailPanel runId={selected} onClose={() => setSelected(undefined)} />}

      <Card>
        <CardHeader>
          <CardTitle>Runs</CardTitle>
          <CardDescription>Search by run id (e.g. RUN-000012 or 12), modulation, file or model name. Click a column header to sort.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-3">
            <div className="relative w-full sm:w-64">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-muted-foreground" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search runs…"
                maxLength={100}
                className="pl-8"
                aria-label="Search runs"
              />
            </div>
            <Select value={modulation} onValueChange={setModulation}>
              <SelectTrigger className="w-40" aria-label="Filter by modulation">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All modulations</SelectItem>
                {classes.data?.map((c) => (
                  <SelectItem key={c.name} value={c.name}>
                    {c.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Select value={level} onValueChange={setLevel}>
              <SelectTrigger className="w-48" aria-label="Filter by reliability">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All reliability levels</SelectItem>
                {(["high", "moderate", "low", "unavailable"] as const).map((l) => (
                  <SelectItem key={l} value={l}>
                    {levelStyle[l].label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Select value={source} onValueChange={setSource}>
              <SelectTrigger className="w-36" aria-label="Filter by source">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All sources</SelectItem>
                <SelectItem value="dataset">Dataset frames</SelectItem>
                <SelectItem value="upload">Uploads</SelectItem>
              </SelectContent>
            </Select>
            <Select value={modelId} onValueChange={setModelId}>
              <SelectTrigger className="w-48" aria-label="Filter by model">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All models</SelectItem>
                {models.data?.map((m) => (
                  <SelectItem key={m.id} value={String(m.id)}>
                    #{m.id} {m.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <div className="ml-auto">
              {confirmClear ? (
                <div className="flex items-center gap-2">
                  <span className="text-xs text-destructive">Delete {filters.model_id ? "this model's" : "all"} runs?</span>
                  <Button size="sm" variant="destructive" disabled={!!busy}
                    onClick={() => void run("clear", () => api.clearPredictions(filters.model_id)).then(() => setConfirmClear(false))}>
                    Confirm
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => setConfirmClear(false)}>Cancel</Button>
                </div>
              ) : (
                <Button size="sm" variant="outline" disabled={!total} onClick={() => setConfirmClear(true)}>
                  <Trash2 /> Clear history
                </Button>
              )}
            </div>
          </div>
          {error && <p className="text-xs text-destructive">{error}</p>}

          {page.loading && !page.data ? (
            <Skeleton className="h-48 w-full" />
          ) : page.error ? (
            <EmptyState icon={History} title="Could not load history" description={page.error.message} />
          ) : total === 0 ? (
            <EmptyState
              icon={History}
              title={q || modulation !== ALL || level !== ALL || source !== ALL || modelId !== ALL ? "No runs match these filters" : "No runs recorded"}
              description="Classify a test frame or an upload on the Signal Classification page and it will appear here."
            />
          ) : (
            <>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Run</TableHead>
                    <TableHead>
                      <button type="button" className="inline-flex items-center gap-1 uppercase" onClick={() => toggleSort("date")}>
                        Date / time <SortIcon col="date" />
                      </button>
                    </TableHead>
                    <TableHead>Predicted</TableHead>
                    <TableHead className="text-right">
                      <button type="button" className="inline-flex items-center gap-1 uppercase" onClick={() => toggleSort("confidence")}>
                        Confidence <SortIcon col="confidence" />
                      </button>
                    </TableHead>
                    <TableHead className="text-right">Calibrated</TableHead>
                    <TableHead>Reliability</TableHead>
                    <TableHead className="text-right">SNR</TableHead>
                    <TableHead>Input</TableHead>
                    <TableHead className="w-52 text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {page.data!.items.map((r) => {
                    const st = levelStyle[r.reliability_level as ReliabilityLevel] ?? levelStyle.unavailable;
                    return (
                      <TableRow key={r.id} className={cn(selected === r.id && "bg-primary/5")}>
                        <TableCell className="font-mono text-xs">{runLabel(r.id)}</TableCell>
                        <TableCell className="whitespace-nowrap text-xs text-muted-foreground">{formatDate(r.created_at)}</TableCell>
                        <TableCell>
                          <span className="font-mono text-xs font-medium">{r.predicted_class}</span>
                          {r.correct !== null && (
                            <Badge variant={r.correct ? "success" : "destructive"} className="ml-2 text-[10px]">
                              {r.correct ? "correct" : `true ${r.true_class}`}
                            </Badge>
                          )}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">{pct(r.confidence)}</TableCell>
                        <TableCell className="text-right font-mono text-xs">{pct(r.calibrated_confidence)}</TableCell>
                        <TableCell>
                          <span className={cn("inline-flex rounded-md border px-2 py-0.5 text-[11px] font-medium", st.cls)}>{r.reliability_level}</span>
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">{r.snr_db === null ? "—" : `${r.snr_db} dB`}</TableCell>
                        <TableCell className="max-w-[12rem] truncate text-xs text-muted-foreground" title={r.filename ?? undefined}>
                          {r.source === "dataset" ? `frame #${r.sample_index}` : r.filename}
                        </TableCell>
                        <TableCell>
                          <div className="flex items-center justify-end gap-1">
                            <Button variant="ghost" size="sm" className="h-7 px-2 text-[11px]" onClick={() => setSelected(r.id)} aria-label={`View ${runLabel(r.id)}`}>
                              <Eye /> View
                            </Button>
                            <RunDownload runId={r.id} size="icon" />
                            <ConfirmDelete label={`Delete ${runLabel(r.id)}`} onConfirm={() => run("del", async () => {
                              await api.deletePrediction(r.id);
                              if (selected === r.id) setSelected(undefined);
                            })} />
                          </div>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground">
                <span>
                  {offset + 1}–{Math.min(offset + pageSize, total)} of {total.toLocaleString()} · page {pageNo} / {pages}
                </span>
                <div className="flex items-center gap-2">
                  <Select value={String(pageSize)} onValueChange={(v) => setPageSize(Number(v))}>
                    <SelectTrigger className="h-8 w-24" aria-label="Rows per page">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {PAGE_SIZES.map((n) => (
                        <SelectItem key={n} value={String(n)}>
                          {n} / page
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <Button size="sm" variant="outline" disabled={offset === 0} onClick={() => setOffset((o) => Math.max(0, o - pageSize))}>
                    Previous
                  </Button>
                  <Button size="sm" variant="outline" disabled={offset + pageSize >= total} onClick={() => setOffset((o) => o + pageSize)}>
                    Next
                  </Button>
                </div>
              </div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
