import {
  AudioWaveform,
  BarChart3,
  Database,
  History,
  LayoutDashboard,
  Settings,
  ShieldCheck,
  Workflow,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  title: string;
  path: string;
  icon: LucideIcon;
  description: string;
}

export interface NavSection {
  label: string;
  items: NavItem[];
}

export const navSections: NavSection[] = [
  {
    label: "Workspace",
    items: [
      { title: "Overview", path: "/", icon: LayoutDashboard, description: "Analysis activity and model status" },
      { title: "Workflow", path: "/workflow", icon: Workflow, description: "Train a model, then analyse an input signal" },
      { title: "Run History", path: "/history", icon: History, description: "Stored analysis runs" },
    ],
  },
  {
    label: "Analysis",
    items: [
      { title: "Signal Visualization", path: "/visualization", icon: AudioWaveform, description: "Waveform, constellation and spectrogram" },
      { title: "Reliability Analyzer", path: "/reliability", icon: ShieldCheck, description: "Calibration and predictive uncertainty" },
      { title: "Model Evaluation", path: "/performance", icon: BarChart3, description: "Training and test-split performance" },
    ],
  },
  {
    label: "Data & System",
    items: [
      { title: "Dataset Explorer", path: "/datasets", icon: Database, description: "RadioML 2016.10a statistics and splits" },
      { title: "Settings", path: "/settings", icon: Settings, description: "Configuration and connection" },
    ],
  },
];

export const navItems: NavItem[] = navSections.flatMap((s) => s.items);

export function findNavItem(pathname: string): NavItem | undefined {
  return navItems.find((item) => (item.path === "/" ? pathname === "/" : pathname.startsWith(item.path)));
}
