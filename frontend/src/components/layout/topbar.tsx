import { ChevronRight, History, Menu } from "lucide-react";
import { Link, useLocation } from "react-router-dom";

import { BackendStatus } from "@/components/common/backend-status";
import { ThemeToggle } from "@/components/common/theme-toggle";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { findNavItem } from "@/lib/navigation";

export function Topbar({ onOpenMobile }: { onOpenMobile: () => void }) {
  const { pathname } = useLocation();
  const current = findNavItem(pathname);

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b bg-background/95 px-4 backdrop-blur sm:px-6">
      <Button variant="ghost" size="icon" className="lg:hidden" onClick={onOpenMobile} aria-label="Open menu">
        <Menu />
      </Button>

      <div className="flex min-w-0 items-center gap-1.5 text-sm">
        <span className="hidden text-muted-foreground sm:inline">Dashboard</span>
        <ChevronRight className="hidden h-3.5 w-3.5 text-muted-foreground/60 sm:inline" />
        <span className="truncate font-medium">{current?.title ?? "Not found"}</span>
      </div>

      <div className="ml-auto flex items-center gap-2">
        <Button asChild variant={pathname.startsWith("/history") ? "secondary" : "outline"} size="sm">
          <Link to="/history" aria-label="Run history">
            <History /> <span className="hidden sm:inline">History</span>
          </Link>
        </Button>
        <BackendStatus className="hidden sm:flex" />
        <Separator orientation="vertical" className="mx-1 hidden h-6 sm:block" />
        <ThemeToggle />
      </div>
    </header>
  );
}
