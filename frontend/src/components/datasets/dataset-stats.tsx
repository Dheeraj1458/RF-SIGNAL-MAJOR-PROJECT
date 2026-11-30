import { BarChart3, Boxes, FileText, Grid3x3, Radio, Ruler, TrendingUp } from "lucide-react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { StatCard } from "@/components/common/stat-card";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { formatBytes } from "@/lib/utils";
import type { DatasetStatistics } from "@/types/api";

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b py-2 last:border-0">
      <dt className="text-xs text-muted-foreground">{k}</dt>
      <dd className="break-all text-right font-mono text-xs">{v}</dd>
    </div>
  );
}

/** Statistics computed by the backend from the ingested file. */
export function DatasetStats({ stats }: { stats: DatasetStatistics }) {
  const snrs = stats.snr_values_db;
  const classes = stats.classes;
  const st = stats.structure;
  const powerDb = stats.mean_power_matrix.map((row) => row.map((v) => (v && v > 0 ? 10 * Math.log10(v) : null)));

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Frames" icon={Boxes} value={stats.num_frames.toLocaleString()} hint="Total I/Q frames in file" />
        <StatCard
          label="Classes"
          icon={Radio}
          value={Object.values(stats.class_counts).filter((v) => v > 0).length}
          hint="Modulations present"
        />
        <StatCard label="Frame length" icon={Ruler} value={stats.frame_length} hint="Complex samples per frame" />
        <StatCard
          label="SNR range"
          icon={TrendingUp}
          value={`${Math.min(...snrs)} … ${Math.max(...snrs)} dB`}
          hint={`${snrs.length} levels${stats.snr_step_db ? `, ${stats.snr_step_db} dB step` : ""}`}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartCard title="Class distribution" description="Frames per modulation class" icon={BarChart3}>
          <Chart
            height={300}
            data={[{ type: "bar", x: classes, y: classes.map((c) => stats.class_counts[c] ?? 0) }]}
            layout={{ xaxis: { type: "category", tickangle: -30 }, yaxis: { title: { text: "Frames" } } }}
          />
        </ChartCard>
        <ChartCard title="SNR distribution" description="Frames per signal-to-noise ratio" icon={BarChart3}>
          <Chart
            height={300}
            data={[{ type: "bar", x: snrs, y: snrs.map((s) => stats.snr_counts[String(s)] ?? 0) }]}
            layout={{ xaxis: { title: { text: "SNR (dB)" }, dtick: stats.snr_step_db ?? undefined }, yaxis: { title: { text: "Frames" } } }}
          />
        </ChartCard>
        <ChartCard title="Class × SNR frame counts" description="Balance of the dataset across both factors" icon={Grid3x3}>
          <Chart
            height={340}
            data={[
              {
                type: "heatmap",
                x: snrs,
                y: classes,
                z: stats.counts_matrix,
                colorscale: "Viridis",
                colorbar: { thickness: 10, outlinewidth: 0 },
                hovertemplate: "%{y} @ %{x} dB<br>%{z} frames<extra></extra>",
              },
            ]}
            layout={{ margin: { l: 64, r: 8, t: 16, b: 44 }, xaxis: { title: { text: "SNR (dB)" } }, yaxis: { type: "category" } }}
          />
        </ChartCard>
        <ChartCard
          title="Mean frame power vs SNR"
          description="10·log10(mean(I² + Q²)) per class, measured from the frames"
          icon={TrendingUp}
        >
          <Chart
            height={340}
            data={classes.map((c, i) => ({
              type: "scatter",
              mode: "lines+markers",
              name: c,
              x: snrs,
              y: powerDb[i],
              marker: { size: 4 },
              line: { width: 1.4 },
            }))}
            layout={{
              showlegend: true,
              legend: { font: { size: 10 } },
              xaxis: { title: { text: "SNR (dB)" } },
              yaxis: { title: { text: "Mean power (dB)" } },
            }}
          />
        </ChartCard>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-primary" /> File structure
            </CardTitle>
            <CardDescription>Read from the pickle during ingestion</CardDescription>
          </CardHeader>
          <CardContent>
            <dl>
              <Row k="File" v={stats.file.name} />
              <Row k="Size" v={formatBytes(stats.file.size_bytes)} />
              <Row k="SHA-256" v={<span title={stats.file.sha256}>{stats.file.sha256.slice(0, 16)}…</span>} />
              <Row k="Container" v={`${st.container} with ${st.num_keys} keys`} />
              <Row k="Key" v={st.key_format} />
              <Row k="Value" v={`${st.value_type} [${st.value_shape.join(", ")}] ${st.value_dtypes.join("/")}`} />
              <Row k="Frames per key" v={st.frames_per_key.min === st.frames_per_key.max ? st.frames_per_key.min : `${st.frames_per_key.min}–${st.frames_per_key.max}`} />
              <Row k="Axis 1" v={st.axis_1.join(" · ")} />
              <Row k="Stacked array" v={`(${st.stacked_shape.join(", ")})`} />
            </dl>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Measured channel statistics</CardTitle>
            <CardDescription>Over every sample in the dataset</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <dl>
              <Row k="I mean / std" v={`${stats.channel_stats.I.mean.toExponential(3)} / ${stats.channel_stats.I.std.toFixed(5)}`} />
              <Row k="Q mean / std" v={`${stats.channel_stats.Q.mean.toExponential(3)} / ${stats.channel_stats.Q.std.toFixed(5)}`} />
              <Row k="Exact duplicate frames" v={stats.exact_duplicate_frames.toLocaleString()} />
            </dl>
            <div>
              <p className="mb-2 text-xs font-medium text-muted-foreground">Not contained in the file (not assumed):</p>
              <div className="flex flex-wrap gap-1.5">
                {stats.not_in_file.map((x) => (
                  <Badge key={x} variant="outline">
                    {x}
                  </Badge>
                ))}
              </div>
            </div>
            {stats.warnings.length > 0 && (
              <div className="rounded-md border border-warning/30 bg-warning/10 p-3 text-xs text-warning">
                {stats.warnings.map((w) => (
                  <p key={w}>{w}</p>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
