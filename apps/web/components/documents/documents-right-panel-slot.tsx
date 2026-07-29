"use client";

import { useEffect } from "react";
import { useLayoutStore } from "@/stores/layout-store";
import { DocumentsRightPanel } from "@/components/documents/documents-right-panel";

export function DocumentsRightPanelSlot() {
  const setRightPanel = useLayoutStore((s) => s.setRightPanel);

  useEffect(() => {
    setRightPanel(<DocumentsRightPanel />);
    return () => setRightPanel(null);
  }, [setRightPanel]);

  return null;
}
