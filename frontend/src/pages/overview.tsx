import { Activity, BarChart3, CircleCheck, CircleDashed, Gauge, History, Radio, ShieldAlert, ShieldCheck, Target, Upload } from "lucide-react";
import { Link } from "react-router-dom";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { EmptyState } from "@/components/common/empty-state";
import { PageHeader } from "@/components/common/page-header";
import { StatCard } from "@/components/common/stat-card";
import { levelStyle } from "@/components/reliability/reliability-card";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn, formatDate } from "@/lib/utils";
import type { ReliabilityLevel } from "@/types/api";

const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);

export default function OverviewPage() {
  const status = useApi(api.systemStatus, { pollMs: 30000 });
  const summary = useApi(() => api.predictionSummary());
  const recent = useApi(() => api.listPredictions({ limit: 8 }));
  const models = useApi(api.listModels);
  const classes = useApi(api.modulationClasses);
  const latest = (models.data ?? []).find((m) => m.status === "trained");
  const snr = useApi(() => api.snrAnalysis(latest!.id), { key: latest?.id ?? 0, enabled: !!latest });

  const s = summary.data;
  const sys = status.data;
  const byClass = (classes.data ?? []).map((c) => ({ name: c.name, n: s?.by_predicted_class[c.name] ?? 0 }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Workspace"
        title="Overview"
        description="RF signal modulation classification with reliability and uncertainty analysis. Every value below is read from the backend."
        actions={
          <>
            <Button asChild size="sm">
              <Link to="/workflow">
                <Upload /> Open workflow
              </Link>
            </Button>
            <Button asChild size="sm" variant="outline">
              <Link to="/history">
                <History /> Run history
              </Link>
            </Button>
          </>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <StatCard label="Analyzed signals" icon={Activity} loading={summary.loading && !s} value={s ? s.total.toLocaleString() : "—"} hint="Stored analysis runs" />
        <StatCard
          label="Model accuracy"
          icon={Target}
          loading={models.loading && !models.data}
          value={latest ? pct(latest.summary?.test_accuracy, 2) : "—"}
          hint={latest ? `Test split · model #${latest.id}` : "No trained model yet"}
        />
        <StatCard
          label="Avg. confidence"
          icon={Gauge}
          loading={summary.loading && !s}
          value={pct(s?.mean_calibrated_confidence ?? s?.mean_confidence)}
          hint={s?.mean_calibrated_confidence != null ? `calibrated · raw ${pct(s.mean_confidence)}` : s?.mean_confidence != null ? "raw softmax" : "No runs yet"}
        />
        <StatCard
          label="High reliability"
          icon={ShieldCheck}
          tone="success"
          loading={summary.loading && !s}
          value={s ? (s.by_reliability_level.high ?? 0).toLocaleString() : "—"}
          hint={s && s.total ? `${pct((s.by_reliability_level.high ?? 0) / s.total, 0)} of runs` : undefined}
        />
        <StatCard
          label="Uncertain"
          icon={ShieldAlert}
          tone="destructive"
          loading={summary.loading && !s}
          value={s ? (s.by_reliability_level.low ?? 0).toLocaleString() : "—"}
          hint={s ? `${(s.by_reliability_level.unavailable ?? 0).toLocaleString()} not assessed (uncalibrated)` : undefined}
        />
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <ChartCard
          title="Modulation distribution"
          description="Predicted class of stored analysis runs"
          icon={BarChart3}
          emptyMessage={s && s.total === 0 ? "No analysis runs yet" : undefined}
        >
          <Chart
            height={280}
            data={[{ type: "bar", x: byClass.map((c) => c.name), y: byClass.map((c) => c.n), hovertemplate: "%{x}: %{y} runs<extra></extra>" }]}
            layout={{ xaxis: { type: "category", tickangle: -30 }, yaxis: { title: { text: "Runs" }, rangemode: "tozero" } }}
          />
        </ChartCard>

        <ChartCard
          title="SNR-wise performance"
          description={latest ? `Test accuracy per SNR, model #${latest.id}${snr.data?.calibrated ? " · with mean calibrated confidence" : ""}` : "Requires a trained model"}
          icon={Radio}
          emptyMessage={!latest ? "No trained model yet" : snr.error ? snr.error.message : undefined}
        >
          {snr.data || !latest ? (
            <Chart
              height={280}
              data={[
                { type: "scatter", mode: "lines+markers", name: "accuracy", x: (snr.data?.snr ?? []).map((r) => r.snr_db), y: (snr.data?.snr ?? []).map((r) => r.accuracy) },
                ...(snr.data?.calibrated
                  ? [{ type: "scatter", mode: "lines", name: "mean calibrated confidence", line: { dash: "dot" }, x: snr.data.snr.map((r) => r.snr_db), y: snr.data.snr.map((r) => r.mean_calibrated_confidence ?? null) }]
                  : []),
              ]}
              layout={{
                showlegend: !!snr.data?.calibrated,
                legend: { orientation: "h", x: 0, y: 1.15 },
                margin: { l: 52, r: 16, t: 28, b: 44 },
                xaxis: { title: { text: "SNR (dB)" } },
                yaxis: { range: [0, 1.02], tickformat: ".0%" },
              }}
            />
          ) : (
            <Skeleton className="h-[280px] w-full" />
          )}
        </ChartCard>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
            <div className="space-y-1">
              <CardTitle>Recent analysis activity</CardTitle>
              <CardDescription>Latest stored runs</CardDescription>
            </div>
            <Button asChild size="sm" variant="ghost">
              <Link to="/history">View all</Link>
            </Button>
          </CardHeader>
          <CardContent>
            {recent.loading && !recent.data ? (
              <Skeleton className="h-40 w-full" />
            ) : recent.error ? (
              <p className="text-sm text-destructive">{recent.error.message}</p>
            ) : !recent.data?.items.length ? (
              <EmptyState
                icon={Activity}
                title="No analysis runs yet"
                description="Analysis runs from the Workflow appear here."
                action={
                  <Button asChild size="sm">
                    <Link to="/workflow">Open Workflow</Link>
                  </Button>
                }
              />
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Run</TableHead>
                    <TableHead>Time</TableHead>
                    <TableHead>Predicted</TableHead>
                    <TableHead className="text-right">Confidence</TableHead>
                    <TableHead>Reliability</TableHead>
                    <TableHead className="text-right">SNR</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {recent.data.items.map((r) => {
                    const st = levelStyle[r.reliability_level as ReliabilityLevel] ?? levelStyle.unavailable;
                    return (
                      <TableRow key={r.id}>
                        <TableCell className="font-mono text-xs">RUN-{String(r.id).padStart(6, "0")}</TableCell>
                        <TableCell className="whitespace-nowrap text-xs text-muted-foreground">{formatDate(r.created_at)}</TableCell>
                        <TableCell className="font-mono text-xs font-medium">{r.predicted_class}</TableCell>
                        <TableCell className="text-right font-mono text-xs">{pct(r.calibrated_confidence ?? r.confidence)}</TableCell>
                        <TableCell>
                          <span className={cn("rounded border px-1.5 py-0.5 text-[11px]", st.cls)}>{r.reliability_level}</span>
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">{r.snr_db === null ? "—" : `${r.snr_db} dB`}</TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle>System</CardTitle>
            <CardDescription>{sys ? `API v${sys.version} · ${sys.environment}` : status.error ? "Backend unreachable" : "Checking…"}</CardDescription>
          </CardHeader>
          <CardContent className="space-y-1.5">
            {sys ? (
              <>
                {[
                  ["Database", sys.database.connected ? `${sys.database.backend} · connected` : "not connected", sys.database.connected],
                  ["Datasets", `${sys.dataset_count} registered`, sys.dataset_count > 0],
                  ["Models", `${sys.trained_model_count} trained of ${sys.model_count}`, sys.trained_model_count > 0],
                  ["Calibrations", `${sys.calibration_count} run(s)`, sys.calibration_count > 0],
                  ...sys.ml_stack.map((p) => [p.name, p.installed ? p.version : "not installed", p.installed] as const),
                ].map(([k, v, ok]) => (
                  <div key={String(k)} className="flex items-center justify-between border-b py-1.5 text-xs last:border-0">
                    <span className="flex items-center gap-2">
                      {ok ? <CircleCheck className="h-3.5 w-3.5 text-success" /> : <CircleDashed className="h-3.5 w-3.5 text-muted-foreground" />}
                      {k}
                    </span>
                    <span className="font-mono text-muted-foreground">{v}</span>
                  </div>
                ))}
              </>
            ) : status.loading ? (
              <Skeleton className="h-40 w-full" />
            ) : (
              <p className="text-xs text-destructive">{status.error?.message}</p>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
