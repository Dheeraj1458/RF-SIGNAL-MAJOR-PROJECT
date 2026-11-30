import { Check, Download, Eye, Loader2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";

interface Props {
  open: boolean;
  runId: number;
  predicted: string;
  confidence: number;
  level: string;
  totalMs: number;
  onViewResults: () => void;
  onClose: () => void;
}

/** Success dialog, shown only after the backend reported all seven stages completed. */
export function CompletionModal({ open, runId, predicted, confidence, level, totalMs, onViewResults, onClose }: Props) {
  const viewRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const [busy, setBusy] = useState<"json" | "csv">();
  const [error, setError] = useState<string>();

  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    viewRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "Tab" && dialogRef.current) {
        const f = dialogRef.current.querySelectorAll<HTMLElement>("button:not([disabled])");
        if (!f.length) return;
        const first = f[0];
        const last = f[f.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      prev?.focus?.();
    };
  }, [open, onClose]);

  if (!open) return null;

  async function download(format: "json" | "csv") {
    setBusy(format);
    setError(undefined);
    try {
      await api.downloadRun(runId, format);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(undefined);
    }
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-foreground/30 animate-in fade-in-0" onClick={onClose} aria-hidden="true" />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="completion-title"
        className="relative w-full max-w-md rounded-lg border bg-card p-6 text-center animate-in fade-in-0 zoom-in-95"
      >
        <button
          type="button"
          onClick={onClose}
          className="absolute right-3 top-3 rounded p-1 text-muted-foreground hover:bg-muted"
          aria-label="Close"
        >
          <X className="h-4 w-4" />
        </button>
        <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-full bg-success text-white">
          <Check className="h-9 w-9" strokeWidth={3} />
        </div>
        <h2 id="completion-title" className="mt-4 text-lg font-semibold tracking-tight">
          Signal Analysis Completed Successfully
        </h2>
        <p className="mt-1 text-sm text-muted-foreground">
          All 7 pipeline stages completed in {totalMs < 1000 ? `${Math.round(totalMs)} ms` : `${(totalMs / 1000).toFixed(1)} s`}.
        </p>
        <dl className="mt-4 grid grid-cols-3 gap-2 rounded-md border bg-muted/60 p-3 text-left">
          <div>
            <dt className="eyebrow">Prediction</dt>
            <dd className="font-mono text-sm font-semibold text-primary">{predicted}</dd>
          </div>
          <div>
            <dt className="eyebrow">Confidence</dt>
            <dd className="font-mono text-sm">{(confidence * 100).toFixed(1)}%</dd>
          </div>
          <div>
            <dt className="eyebrow">Reliability</dt>
            <dd className="font-mono text-sm capitalize">{level}</dd>
          </div>
        </dl>
        <p className="mt-2 font-mono text-[11px] text-muted-foreground">
          Stored as RUN-{String(runId).padStart(6, "0")}
        </p>
        <div className="mt-5 flex flex-col gap-2 sm:flex-row sm:justify-center">
          <Button ref={viewRef} onClick={onViewResults}>
            <Eye /> View Results
          </Button>
          <Button variant="outline" disabled={!!busy} onClick={() => void download("json")}>
            {busy === "json" ? <Loader2 className="animate-spin" /> : <Download />} Download Report
          </Button>
          <Button variant="ghost" onClick={onClose}>
            Close
          </Button>
        </div>
        <button
          type="button"
          className="mt-3 text-xs text-primary underline-offset-2 hover:underline disabled:opacity-50"
          disabled={!!busy}
          onClick={() => void download("csv")}
        >
          {busy === "csv" ? "Preparing CSV…" : "Download as CSV instead"}
        </button>
        {error && <p className="mt-2 text-xs text-destructive">{error}</p>}
      </div>
    </div>
  );
}
