import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";

import { AppLayout } from "@/components/layout/app-layout";
import { TooltipProvider } from "@/components/ui/tooltip";
import DatasetsPage from "@/pages/datasets";
import HistoryPage from "@/pages/history";
import NotFoundPage from "@/pages/not-found";
import OverviewPage from "@/pages/overview";
import PerformancePage from "@/pages/performance";
import ReliabilityPage from "@/pages/reliability";
import SettingsPage from "@/pages/settings";
import VisualizationPage from "@/pages/visualization";
import WorkflowPage from "@/pages/workflow";
import { ThemeProvider } from "@/providers/theme-provider";

const router = createBrowserRouter([
  {
    path: "/",
    element: <AppLayout />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: "workflow", element: <WorkflowPage /> },
      // the former separate pages now live in the single workflow
      { path: "input", element: <Navigate to="/workflow" replace /> },
      { path: "analyzer", element: <Navigate to="/workflow" replace /> },
      { path: "classification", element: <Navigate to="/workflow" replace /> },
      { path: "visualization", element: <VisualizationPage /> },
      { path: "reliability", element: <ReliabilityPage /> },
      { path: "history", element: <HistoryPage /> },
      { path: "performance", element: <PerformancePage /> },
      { path: "datasets", element: <DatasetsPage /> },
      { path: "settings", element: <SettingsPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
]);

export default function App() {
  return (
    <ThemeProvider>
      <TooltipProvider delayDuration={200}>
        <RouterProvider router={router} />
      </TooltipProvider>
    </ThemeProvider>
  );
}
