import { TriangleAlert } from "lucide-react";
import { Component, type ErrorInfo, type ReactNode } from "react";

import { Button } from "@/components/ui/button";

interface State {
  error: Error | null;
}

/** Catches render errors in a page so one broken view never blanks the whole dashboard. */
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Development aid only; no user data is included.
    if (import.meta.env.DEV) console.error("Page error:", error, info.componentStack);
  }

  componentDidUpdate(prev: { resetKey?: string }): void {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="mx-auto mt-12 max-w-lg space-y-4 rounded-lg border border-destructive/30 bg-destructive/5 p-6 text-center">
        <TriangleAlert className="mx-auto h-8 w-8 text-destructive" />
        <div className="space-y-1">
          <p className="font-medium">This page failed to render</p>
          <p className="text-xs text-muted-foreground">
            The rest of the dashboard still works. Try reloading; if it persists, check the browser console.
          </p>
        </div>
        <Button size="sm" variant="outline" onClick={() => this.setState({ error: null })}>
          Try again
        </Button>
      </div>
    );
  }
}
