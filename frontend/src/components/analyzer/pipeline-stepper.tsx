import { Check, X } from "lucide-react";

import { cn } from "@/lib/utils";

export type StageStatus = "pending" | "processing" | "completed" | "failed";

export interface PipelineStage {
  key: string;
  label: string;
  status: StageStatus;
  durationMs?: number;
  error?: string;
}

/** Bubble diameter in px. The track is positioned at exactly half of this value. */
const BUBBLE = 36;

/**
 * Horizontal connected bubble stepper:   o────o────o────o────o────o────o
 *
 * Geometry: the stages are laid out in N equal-width grid columns with each bubble
 * centred in its column and top-aligned. The track therefore runs from the centre of
 * column 1 (left = 50% / N) to the centre of column N (right = 50% / N) at
 * top = BUBBLE / 2 with translateY(-50%), so it passes through the exact horizontal
 * centre of every bubble. Bubbles sit above the track (z-index) and labels below.
 */
export function PipelineStepper({ stages, className }: { stages: PipelineStage[]; className?: string }) {
  const n = stages.length;
  const lastCompleted = stages.reduce((acc, s, i) => (s.status === "completed" ? i : acc), -1);
  // Fraction of the track (between first and last bubble centres) that is green.
  const greenFraction = n > 1 ? Math.max(0, lastCompleted) / (n - 1) : 0;
  const inset = `calc(100% / ${n} / 2)`;

  return (
    <div className={cn("overflow-x-auto scrollbar-thin", className)}>
      <ol
        className="relative grid min-w-[680px]"
        style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}
        aria-label="Analysis pipeline"
      >
        {/* grey base track */}
        <span
          aria-hidden="true"
          className="absolute h-[3px] -translate-y-1/2 rounded-full bg-pending"
          style={{ top: BUBBLE / 2 + 4, left: inset, right: inset }}
        />
        {/* green progress track (up to the last completed stage) */}
        <span
          aria-hidden="true"
          className="absolute h-[3px] -translate-y-1/2 rounded-full bg-success transition-[width] duration-500 ease-out"
          style={{
            top: BUBBLE / 2 + 4,
            left: inset,
            width: `calc((100% - 100% / ${n}) * ${greenFraction})`,
          }}
        />
        {stages.map((s, i) => (
          <li key={s.key} className="relative z-10 flex flex-col items-center px-1 text-center" aria-current={s.status === "processing" ? "step" : undefined}>
            <span
              className={cn(
                "flex items-center justify-center rounded-full border-2 font-mono text-xs font-semibold transition-colors duration-300",
                s.status === "pending" && "border-pending bg-card text-muted-foreground",
                s.status === "processing" && "animate-pipeline-pulse border-signal bg-signal text-white",
                s.status === "completed" && "border-success bg-success text-white",
                s.status === "failed" && "border-destructive bg-destructive text-white",
              )}
              style={{ width: BUBBLE, height: BUBBLE, marginTop: 4 }}
              title={s.error ?? s.label}
            >
              {s.status === "completed" ? (
                <Check className="h-4 w-4" strokeWidth={3} aria-label="completed" />
              ) : s.status === "failed" ? (
                <X className="h-4 w-4" strokeWidth={3} aria-label="failed" />
              ) : s.status === "processing" ? (
                <span className="h-2 w-2 animate-pulse rounded-full bg-white" aria-label="processing" />
              ) : (
                i + 1
              )}
            </span>
            <span
              className={cn(
                "mt-2 text-[11.5px] font-medium leading-tight",
                s.status === "pending" && "text-muted-foreground",
                s.status === "processing" && "text-signal",
                s.status === "completed" && "text-foreground",
                s.status === "failed" && "text-destructive",
              )}
            >
              {s.label}
            </span>
            <span className="mt-0.5 h-4 font-mono text-[10px] text-muted-foreground">
              {s.status === "completed" && s.durationMs !== undefined
                ? `${s.durationMs < 1000 ? `${Math.round(s.durationMs)} ms` : `${(s.durationMs / 1000).toFixed(1)} s`}`
                : s.status === "processing"
                  ? "running…"
                  : s.status === "failed"
                    ? "failed"
                    : ""}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}
