import { BarChart3, Check, Database, FileDown, ShieldCheck, X } from "lucide-react";
import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";

import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import type { PipelineRun } from "@/lib/pipeline";

const pct = (v: number | null | undefined, d = 2) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);

/** Shown only after all seven training-pipeline stages completed. */
export function TrainingDoneModal({ run, onClose, onContinue }: { run: PipelineRun; onClose: () => void; onContinue: () => void }) {
  const s = run.summary!;
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-foreground/30" onClick={onClose} aria-hidden="true" />
      <div role="dialog" aria-modal="true" aria-labelledby="pipeline-done" className="relative w-full max-w-lg rounded-lg border bg-card p-6 text-center animate-in fade-in-0 zoom-in-95">
        <button type="button" onClick={onClose} className="absolute right-3 top-3 rounded p-1 text-muted-foreground hover:bg-muted" aria-label="Close">
          <X className="h-4 w-4" />
        </button>
        <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-full bg-success text-white">
          <Check className="h-9 w-9" strokeWidth={3} />
        </div>
        <h2 id="pipeline-done" className="mt-4 text-lg font-semibold">Model Training Completed Successfully</h2>
        <p className="mt-1 text-sm text-muted-foreground">All 7 stages finished. The trained model is ready for signal analysis; its metrics are shown in every dashboard tab.</p>
        <dl className="mt-4 grid grid-cols-2 gap-2 rounded-md border bg-muted/60 p-3 text-left sm:grid-cols-4">
          {[
            ["Test accuracy", pct(s.test_accuracy)],
            ["Macro F1", pct(s.test_macro_f1)],
            ["ECE (calibrated)", pct(s.test_ece_after)],
            ["Temperature", s.temperature?.toFixed(3) ?? "—"],
          ].map(([k, v]) => (
            <div key={k}>
              <dt className="eyebrow">{k}</dt>
              <dd className="font-mono text-sm font-semibold">{v}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-5 flex flex-wrap justify-center gap-2">
          <Button size="sm" onClick={onContinue}>Continue: analyse a signal</Button>
          <Button asChild size="sm" variant="outline"><Link to="/performance"><BarChart3 /> Model Evaluation</Link></Button>
          <Button asChild size="sm" variant="outline"><Link to="/reliability"><ShieldCheck /> Reliability</Link></Button>
          <Button asChild size="sm" variant="outline"><Link to="/datasets"><Database /> Dataset</Link></Button>
          <Button size="sm" variant="outline" onClick={() => void api.exportReport(s.model_id, "markdown")}><FileDown /> Report</Button>
          <Button ref={closeRef} size="sm" variant="ghost" onClick={onClose}>Close</Button>
        </div>
      </div>
    </div>
  );
}
