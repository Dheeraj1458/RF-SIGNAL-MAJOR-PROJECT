import { cn } from "@/lib/utils";

type Status = "online" | "offline" | "pending";

const colors: Record<Status, string> = {
  online: "bg-success",
  offline: "bg-destructive",
  pending: "bg-warning",
};

export function StatusDot({ status, className }: { status: Status; className?: string }) {
  return (
    <span className={cn("relative inline-flex h-2 w-2", className)}>
      {status === "online" && (
        <span className={cn("absolute inline-flex h-full w-full animate-ping rounded-full opacity-40", colors[status])} />
      )}
      <span className={cn("relative inline-flex h-2 w-2 rounded-full", colors[status])} />
    </span>
  );
}
