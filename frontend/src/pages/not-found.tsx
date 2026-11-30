import { RadioTower } from "lucide-react";
import { Link } from "react-router-dom";

import { EmptyState } from "@/components/common/empty-state";
import { Button } from "@/components/ui/button";

export default function NotFoundPage() {
  return (
    <EmptyState
      className="mt-12"
      icon={RadioTower}
      title="No signal at this address"
      description="The page you requested does not exist."
      action={
        <Button asChild size="sm">
          <Link to="/">Back to overview</Link>
        </Button>
      }
    />
  );
}
