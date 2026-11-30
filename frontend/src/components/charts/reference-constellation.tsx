import { Crosshair } from "lucide-react";
import { useMemo, useState } from "react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { referenceConstellation, referenceSchemes, schemeInfo, type ReferenceScheme } from "@/lib/constellations";

/** Ideal, analytically computed constellations, for comparison with measured frames. */
export function ReferenceConstellation() {
  const [scheme, setScheme] = useState<ReferenceScheme>("QAM16");
  const points = useMemo(() => referenceConstellation(scheme), [scheme]);
  const avgEnergy = points.reduce((acc, p) => acc + p.i * p.i + p.q * p.q, 0) / points.length;
  const info = schemeInfo[scheme];

  return (
    <div className="grid gap-6 lg:grid-cols-4">
      <ChartCard
        className="lg:col-span-3"
        title={`${scheme} ideal constellation`}
        description="Noise-free symbol positions, normalised to unit average energy"
        icon={Crosshair}
        badge={<Badge variant="outline">Theoretical reference</Badge>}
      >
        <Chart
          height={400}
          data={[
            {
              type: "scatter",
              mode: "markers",
              x: points.map((p) => p.i),
              y: points.map((p) => p.q),
              text: points.map((p) => `symbol ${p.symbol}`),
              hovertemplate: "%{text}<br>I = %{x:.3f}<br>Q = %{y:.3f}<extra></extra>",
              marker: { size: scheme === "QAM64" ? 8 : 12, line: { width: 1, color: "rgba(255,255,255,0.35)" } },
            },
          ]}
          layout={{
            xaxis: { title: { text: "In-phase (I)" }, range: [-1.6, 1.6], zeroline: true },
            yaxis: { title: { text: "Quadrature (Q)" }, range: [-1.6, 1.6], zeroline: true, scaleanchor: "x" },
          }}
        />
      </ChartCard>

      <Card>
        <CardHeader>
          <CardTitle>Reference scheme</CardTitle>
          <CardDescription>
            Measured RadioML frames are not symbol-synchronised, so their points trace the transitions between symbols
            rather than forming clean clusters like these.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="space-y-2">
            <Label htmlFor="scheme">Modulation</Label>
            <Select value={scheme} onValueChange={(v) => setScheme(v as ReferenceScheme)}>
              <SelectTrigger id="scheme">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {referenceSchemes.map((s) => (
                  <SelectItem key={s} value={s}>
                    {s}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <dl className="space-y-3 text-sm">
            {[
              ["Family", info.family],
              ["Order (M)", String(points.length)],
              ["Bits / symbol", String(info.bitsPerSymbol)],
              ["Avg. symbol energy", avgEnergy.toFixed(3)],
            ].map(([k, v]) => (
              <div key={k} className="flex items-baseline justify-between gap-3 border-b pb-2 last:border-0">
                <dt className="text-xs text-muted-foreground">{k}</dt>
                <dd className="text-right font-mono text-xs">{v}</dd>
              </div>
            ))}
          </dl>
        </CardContent>
      </Card>
    </div>
  );
}
