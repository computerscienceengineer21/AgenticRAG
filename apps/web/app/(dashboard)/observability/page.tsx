import { ObservabilityRightPanelSlot } from "@/components/observability/observability-right-panel-slot";
import { ObservabilityDashboard } from "@/components/observability/dashboard";

export default function ObservabilityPage() {
  return (
    <>
      <ObservabilityRightPanelSlot />
      <ObservabilityDashboard />
    </>
  );
}
