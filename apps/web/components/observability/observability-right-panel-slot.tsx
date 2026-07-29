"use client";

import { useEffect } from "react";
import { useLayoutStore } from "@/stores/layout-store";
import { ObservabilityRightPanel } from "@/components/observability/observability-right-panel";

export function ObservabilityRightPanelSlot() {
  const setRightPanel = useLayoutStore((s) => s.setRightPanel);

  useEffect(() => {
    setRightPanel(<ObservabilityRightPanel />);
    return () => setRightPanel(null);
  }, [setRightPanel]);

  return null;
}
