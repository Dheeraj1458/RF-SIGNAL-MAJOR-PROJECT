import { Loader2, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Two-step delete: the first click arms the button ("Confirm?"), a second click within
 * 4 s performs the action. Prevents one-click loss of trained models / datasets.
 */
export function ConfirmDelete({
  onConfirm, label, disabled, className,
}: {
  onConfirm: () => Promise<unknown> | void;
  label: string;
  disabled?: boolean;
  className?: string;
}) {
  const [armed, setArmed] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), 4000);
    return () => window.clearTimeout(t);
  }, [armed]);

  if (armed) {
    return (
      <Button type="button" size="sm" variant="destructive" className={cn("h-7 px-2 text-[11px]", className)} disabled={busy}
        aria-label={`Confirm: ${label}`}
        onClick={async (e) => {
          e.stopPropagation();
          setBusy(true);
          try {
            await onConfirm();
          } finally {
            setBusy(false);
            setArmed(false);
          }
        }}>
        {busy ? <Loader2 className="animate-spin" /> : <Trash2 />} Confirm?
      </Button>
    );
  }
  return (
    <Button type="button" variant="ghost" size="icon" disabled={disabled} aria-label={label} title={label}
      className={cn("h-7 w-7 text-muted-foreground hover:text-destructive", className)}
      onClick={(e) => { e.stopPropagation(); setArmed(true); }}>
      <Trash2 />
    </Button>
  );
}
