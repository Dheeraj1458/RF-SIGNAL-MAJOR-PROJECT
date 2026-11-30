import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { StatusDot } from "./status-dot";

/** Live backend connectivity pill; polls /api/health. */
export function BackendStatus({ className }: { className?: string }) {
  const { data, error, loading } = useApi(api.health, { pollMs: 15000 });
  const status = data && !error ? "online" : loading && !error ? "pending" : "offline";
  const label = status === "online" ? `API v${data?.version}` : status === "pending" ? "Connecting…" : "API offline";

  return (
    <div
      className={cn(
        "flex items-center gap-2 rounded-full border bg-card/60 px-3 py-1 font-mono text-[11px] text-muted-foreground",
        className,
      )}
      title={error?.message}
    >
      <StatusDot status={status} />
      <span>{label}</span>
    </div>
  );
}
