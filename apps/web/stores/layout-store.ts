"use client";

import { create } from "zustand";

type LayoutState = {
  rightPanel: React.ReactNode | null;
  setRightPanel: (panel: React.ReactNode | null) => void;
};

export const useLayoutStore = create<LayoutState>()((set) => ({
  rightPanel: null,
  setRightPanel: (panel) => set({ rightPanel: panel }),
}));
