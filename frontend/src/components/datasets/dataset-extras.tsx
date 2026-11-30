import { Activity, Crosshair, Radio, Shuffle } from "lucide-react";
import { useEffect, useState } from "react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import type { DatasetStatistics } from "@/types/api";

/** The 11 supported RadioML 2016.10a classes with the frame count measured in this dataset. */
export function SupportedClasses({ stats }: { stats: DatasetStatistics }) {
  const classes = useApi(api.modulationClasses);
  return (
    <Card>
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2">
          <Radio className="h-4 w-4 text-primary" /> Supported modulation classes
        </CardTitle>
        <CardDescription>Label index order used by the model; frame counts measured from the file</CardDescription>
      </CardHeader>
      <CardContent>
        {classes.data ? (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-12">#</TableHead>
                <TableHead>Class</TableHead>
                <TableHead>Type</TableHead>
                <TableHead>Family</TableHead>
                <TableHead className="text-right">Frames</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {classes.data.map((c) => (
                <TableRow key={c.name}>
                  <TableCell className="font-mono text-xs text-muted-foreground">{c.index}</TableCell>
                  <TableCell className="font-mono text-xs font-medium">{c.name}</TableCell>
                  <TableCell>
                    <Badge variant={c.type === "digital" ? "default" : "secondary"} className="text-[10px]">
                      {c.type}
                    </Badge>
                  </TableCell>
                  <TableCell className="text-xs text-muted-foreground">{c.family} · {c.description}</TableCell>
                  <TableCell className="text-right font-mono text-xs">{(stats.class_counts[c.name] ?? 0).toLocaleString()}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : (
          <Skeleton className="h-48 w-full" />
        )}
      </CardContent>
    </Card>
  );
}

/** Real I/Q frame from the dataset for a chosen class and SNR. */
export function SamplePreview({ datasetId, stats }: { datasetId: number; stats: DatasetStatistics }) {
  const [cls, setCls] = useState(stats.classes[0]);
  const [snr, setSnr] = useState(String(stats.snr_values_db[stats.snr_values_db.length - 1]));
  const [pos, setPos] = useState(0);
  useEffect(() => setPos(0), [cls, snr]);
  const list = useApi(() => api.listSamples(datasetId, { modulation: cls, snr_db: Number(snr), offset: pos, limit: 1 }), {
    key: `${datasetId}|${cls}|${snr}|${pos}`,
  });
  const ref = list.data?.items[0];
  const frame = useApi(() => api.analyzeSample(datasetId, ref!.index, "none"), { key: ref?.index ?? -1, enabled: !!ref });
  const a = frame.data?.analysis;
  const n = a ? a.i.map((_, k) => k) : [];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <div className="space-y-1.5">
          <Label className="text-xs">Class</Label>
          <Select value={cls} onValueChange={setCls}>
            <SelectTrigger className="h-8 w-32 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {stats.classes.map((c) => (
                <SelectItem key={c} value={c}>
                  {c}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="space-y-1.5">
          <Label className="text-xs">SNR</Label>
          <Select value={snr} onValueChange={setSnr}>
            <SelectTrigger className="h-8 w-28 text-xs">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {stats.snr_values_db.map((s) => (
                <SelectItem key={s} value={String(s)}>
                  {s} dB
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <Button size="sm" variant="outline" disabled={!list.data || list.data.total <= 1}
          onClick={() => setPos(Math.floor(Math.random() * (list.data?.total ?? 1)))}>
          <Shuffle /> Another frame
        </Button>
        <span className="font-mono text-xs text-muted-foreground">
          {ref ? `frame #${ref.index} · ${cls} · ${snr} dB · ${list.data?.total} frames in this cell` : list.loading ? "loading…" : "no frame"}
        </span>
      </div>
      <div className="grid gap-5 lg:grid-cols-2">
        <ChartCard title="Sample I/Q waveform" description="Raw amplitudes of a real dataset frame" icon={Activity}>
          {a ? (
            <Chart
              height={240}
              data={[
                { type: "scatter", mode: "lines", name: "I", x: n, y: a.i, line: { width: 1.4 } },
                { type: "scatter", mode: "lines", name: "Q", x: n, y: a.q, line: { width: 1.4 } },
              ]}
              layout={{ showlegend: true, legend: { orientation: "h", x: 0, y: 1.15 }, margin: { l: 52, r: 16, t: 28, b: 40 }, xaxis: { title: { text: "Sample n" } } }}
            />
          ) : (
            <Skeleton className="h-[240px] w-full" />
          )}
        </ChartCard>
        <ChartCard title="Sample constellation" description="Q[n] vs I[n]" icon={Crosshair}>
          {a ? (
            <Chart
              height={240}
              data={[{ type: "scatter", mode: "markers", x: a.i, y: a.q, marker: { size: 4 } }]}
              layout={{ xaxis: { title: { text: "I" }, zeroline: true }, yaxis: { title: { text: "Q" }, zeroline: true, scaleanchor: "x" } }}
            />
          ) : (
            <Skeleton className="h-[240px] w-full" />
          )}
        </ChartCard>
      </div>
    </div>
  );
}
