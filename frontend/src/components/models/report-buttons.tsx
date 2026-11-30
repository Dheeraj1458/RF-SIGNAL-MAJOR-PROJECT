import { FileDown, Loader2 } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";

/** Download the backend-generated evaluation report (built from stored results only). */
export function ReportButtons({ modelId }: { modelId: number }) {
  const [busy, setBusy] = useState<"markdown" | "json">();
  const [error, setError] = useState<string>();

  async function get(format: "markdown" | "json") {
    setBusy(format);
    setError(undefined);
    try {
      await api.exportReport(modelId, format);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(undefined);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      {(["markdown", "json"] as const).map((f) => (
        <Button key={f} size="sm" variant="outline" disabled={!!busy} onClick={() => void get(f)}>
          {busy === f ? <Loader2 className="animate-spin" /> : <FileDown />}
          Report ({f === "markdown" ? ".md" : ".json"})
        </Button>
      ))}
      {error && <span className="text-xs text-destructive">{error}</span>}
    </div>
  );
}
