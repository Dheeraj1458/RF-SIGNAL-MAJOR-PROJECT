import { TriangleAlert } from "lucide-react";

import type { MlRuntime } from "@/types/api";

/** Shown when the API's Python environment has no TensorFlow. */
export function RuntimeBanner({ runtime }: { runtime: MlRuntime | undefined }) {
  if (!runtime || runtime.tensorflow_available) return null;
  return (
    <div className="flex items-start gap-3 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-sm">
      <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-warning" />
      <div className="space-y-0.5">
        <p className="font-medium">TensorFlow unavailable on the API server</p>
        <p className="text-xs leading-relaxed text-muted-foreground">{runtime.reason}</p>
      </div>
    </div>
  );
}
