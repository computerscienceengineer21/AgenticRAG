"use client";

import { useEffect } from "react";
import { useLayoutStore } from "@/stores/layout-store";
import { PipelineView } from "@/components/playground/pipeline-view";

export function RightPanelSlot() {
  const setRightPanel = useLayoutStore((s) => s.setRightPanel);

  useEffect(() => {
    setRightPanel(<PipelineView />);
    return () => setRightPanel(null);
  }, [setRightPanel]);

  return null;
}
