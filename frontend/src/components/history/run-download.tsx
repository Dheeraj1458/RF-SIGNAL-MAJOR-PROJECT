import { Download, Loader2 } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";

/** Download ONE stored run (JSON or CSV) by its id. */
export function RunDownload({ runId, size = "sm", className }: { runId: number; size?: "sm" | "icon"; className?: string }) {
  const [busy, setBusy] = useState<"json" | "csv">();
  const [error, setError] = useState<string>();

  async function get(format: "json" | "csv") {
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
    <div className={cn("flex flex-wrap items-center gap-1.5", className)}>
      {(["json", "csv"] as const).map((f) => (
        <Button
          key={f}
          type="button"
          variant="outline"
          size="sm"
          className={size === "icon" ? "h-7 px-2 text-[11px]" : undefined}
          disabled={!!busy}
          onClick={() => void get(f)}
          aria-label={`Download run ${runId} as ${f.toUpperCase()}`}
        >
          {busy === f ? <Loader2 className="animate-spin" /> : <Download />}
          {f.toUpperCase()}
        </Button>
      ))}
      {error && <span className="text-xs text-destructive">{error}</span>}
    </div>
  );
}
