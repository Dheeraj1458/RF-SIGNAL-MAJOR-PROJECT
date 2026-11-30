import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface ChartCardProps {
  title: string;
  description?: string;
  icon?: LucideIcon;
  badge?: ReactNode;
  /** When set, the chart frame is dimmed and this message is shown on top. */
  emptyMessage?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function ChartCard({ title, description, icon: Icon, badge, emptyMessage, children, className }: ChartCardProps) {
  return (
    <Card className={cn("overflow-hidden", className)}>
      <CardHeader className="flex-row items-start justify-between gap-3 space-y-0 border-b bg-muted/60 px-4 py-2.5">
        <div className="flex min-w-0 items-start gap-3">
          {Icon && (
            <div className="mt-0.5 text-primary">
              <Icon className="h-4 w-4" />
            </div>
          )}
          <div className="min-w-0 space-y-0.5">
            <CardTitle className="text-[13px] font-semibold">{title}</CardTitle>
            {description && <CardDescription className="text-xs">{description}</CardDescription>}
          </div>
        </div>
        {badge}
      </CardHeader>
      <CardContent className="relative p-3">
        <div className={cn(emptyMessage && "pointer-events-none opacity-40 blur-[0.5px]")}>{children}</div>
        {emptyMessage && (
          <div className="absolute inset-0 flex items-center justify-center p-6">
            <div className="rounded-lg border bg-card/90 px-4 py-3 text-center text-xs text-muted-foreground shadow-sm backdrop-blur">
              {emptyMessage}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
