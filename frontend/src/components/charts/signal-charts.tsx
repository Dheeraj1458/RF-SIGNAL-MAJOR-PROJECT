import { Activity, Crosshair, Grid3x3, Waves } from "lucide-react";
import { useMemo } from "react";

import { Chart } from "@/components/charts/chart";
import { ChartCard } from "@/components/common/chart-card";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { fmt } from "@/lib/utils";
import { useTheme } from "@/providers/theme-provider";
import type { SignalAnalysis } from "@/types/api";

const NORM_LABEL: Record<SignalAnalysis["normalization"], string> = {
  none: "raw amplitude",
  unit_energy: "unit-energy normalised",
  max_abs: "peak normalised",
};

/** Waveform, constellation, PSD, spectrogram and measured statistics for one analysed frame. */
export function SignalCharts({ analysis }: { analysis: SignalAnalysis }) {
  const { resolvedTheme } = useTheme();
  const dark = resolvedTheme === "dark";
  const n = useMemo(() => Array.from({ length: analysis.length }, (_, k) => k), [analysis.length]);
  const lim = useMemo(() => {
    const m = Math.max(...analysis.i.map(Math.abs), ...analysis.q.map(Math.abs), 1e-9);
    return m * 1.1;
  }, [analysis]);
  const norm = NORM_LABEL[analysis.normalization];
  const s = analysis.stats;

  return (
    <div className="space-y-6">
      <div className="grid gap-6 xl:grid-cols-2">
        <ChartCard title="I/Q waveform" description={`In-phase and quadrature vs sample index · ${norm}`} icon={Activity}>
          <Chart
            height={300}
            data={[
              { type: "scatter", mode: "lines", name: "I (real)", x: n, y: analysis.i, line: { width: 1.6 } },
              { type: "scatter", mode: "lines", name: "Q (imag)", x: n, y: analysis.q, line: { width: 1.6 } },
            ]}
            layout={{
              showlegend: true,
              legend: { orientation: "h", x: 0, y: 1.12 },
              margin: { l: 52, r: 16, t: 28, b: 44 },
              xaxis: { title: { text: "Sample index n" } },
              yaxis: { title: { text: "Amplitude" } },
            }}
          />
        </ChartCard>

        <ChartCard title="Constellation" description="Q[n] vs I[n]: each point is one complex sample" icon={Crosshair}>
          <Chart
            height={300}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                x: analysis.i,
                y: analysis.q,
                text: n.map((k) => `n = ${k}`),
                hovertemplate: "%{text}<br>I = %{x:.4f}<br>Q = %{y:.4f}<extra></extra>",
                line: { width: 0.6, color: dark ? "rgba(96,165,250,0.30)" : "rgba(37,99,235,0.25)" },
                marker: { size: 5, color: n, colorscale: "Viridis", showscale: false },
              },
            ]}
            layout={{
              xaxis: { title: { text: "In-phase I" }, range: [-lim, lim], zeroline: true },
              yaxis: { title: { text: "Quadrature Q" }, range: [-lim, lim], zeroline: true, scaleanchor: "x" },
            }}
          />
        </ChartCard>

        <ChartCard
          title="Power spectral density"
          description={`Welch, Hann window, ${analysis.psd.nperseg}-sample segments · two-sided`}
          icon={Waves}
        >
          <Chart
            height={300}
            data={[
              {
                type: "scatter",
                mode: "lines",
                x: analysis.psd.freqs,
                y: analysis.psd.power_db,
                fill: "tozeroy",
                line: { width: 1.6 },
              },
            ]}
            layout={{
              xaxis: { title: { text: "Normalised frequency (cycles/sample)" }, range: [-0.5, 0.5] },
              yaxis: { title: { text: "PSD (dB)" } },
            }}
          />
        </ChartCard>

        <ChartCard
          title="Spectrogram"
          description={`STFT, Hann window, ${analysis.spectrogram.nperseg}-sample segments, 75 % overlap`}
          icon={Grid3x3}
        >
          <Chart
            height={300}
            data={[
              {
                type: "heatmap",
                x: analysis.spectrogram.times,
                y: analysis.spectrogram.freqs,
                z: analysis.spectrogram.power_db,
                colorscale: "Viridis",
                colorbar: { title: { text: "dB", side: "right" }, thickness: 10, outlinewidth: 0 },
                hovertemplate: "t = %{x}<br>f = %{y:.3f}<br>%{z:.1f} dB<extra></extra>",
              },
            ]}
            layout={{
              margin: { l: 52, r: 8, t: 16, b: 44 },
              xaxis: { title: { text: "Time (samples)" } },
              yaxis: { title: { text: "Norm. frequency" } },
            }}
          />
        </ChartCard>
      </div>

      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Measured frame statistics (before normalisation)</CardTitle>
        </CardHeader>
        <CardContent>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-3 lg:grid-cols-5">
            {[
              ["Samples (N)", String(s.length)],
              ["Mean power", fmt(s.mean_power)],
              ["Peak power", fmt(s.peak_power)],
              ["RMS amplitude", fmt(s.rms_amplitude)],
              ["PAPR", s.papr_db === null ? "—" : `${s.papr_db.toFixed(2)} dB`],
              ["I mean (DC)", fmt(s.i_mean)],
              ["Q mean (DC)", fmt(s.q_mean)],
              ["I std", fmt(s.i_std)],
              ["Q std", fmt(s.q_std)],
            ].map(([k, v]) => (
              <div key={k}>
                <dt className="text-[11px] uppercase tracking-wider text-muted-foreground">{k}</dt>
                <dd className="font-mono text-sm">{v}</dd>
              </div>
            ))}
          </dl>
        </CardContent>
      </Card>
    </div>
  );
}
