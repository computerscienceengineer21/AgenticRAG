"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

import type { QueryRun, UploadableDocument } from "@/lib/types";

type ConsoleState = {
  documents: UploadableDocument[];
  queryRuns: QueryRun[];
  selectedDocumentIds: string[];
  selectedQueryRunId: string | undefined;
  addDocument: (document: UploadableDocument) => void;
  updateDocument: (id: string, patch: Partial<UploadableDocument>) => void;
  deleteDocument: (id: string) => void;
  toggleDocument: (id: string) => void;
  setSelectedDocuments: (ids: string[]) => void;
  clearSelection: () => void;
  selectQueryRun: (id: string | undefined) => void;
  addQueryRun: (run: QueryRun) => void;
  updateQueryRun: (id: string, patch: Partial<QueryRun>) => void;
  clearRuns: () => void;
};

export const useConsoleStore = create<ConsoleState>()(
  persist(
    (set) => ({
      documents: [],
      queryRuns: [],
      selectedDocumentIds: [],
      selectedQueryRunId: undefined,
      addDocument: (document) =>
        set((state) => ({
          documents: [document, ...state.documents],
        })),
      updateDocument: (id, patch) =>
        set((state) => ({
          documents: state.documents.map((document) =>
            document.id === id ? { ...document, ...patch } : document,
          ),
        })),
      deleteDocument: (id) =>
        set((state) => ({
          documents: state.documents.filter((document) => document.id !== id),
          selectedDocumentIds: state.selectedDocumentIds.filter(
            (selectedId) => selectedId !== id,
          ),
        })),
      toggleDocument: (id) =>
        set((state) => ({
          selectedDocumentIds: state.selectedDocumentIds.includes(id)
            ? state.selectedDocumentIds.filter((selectedId) => selectedId !== id)
            : [...state.selectedDocumentIds, id],
        })),
      setSelectedDocuments: (ids) => set({ selectedDocumentIds: ids }),
      clearSelection: () => set({ selectedDocumentIds: [] }),
      selectQueryRun: (id) => set({ selectedQueryRunId: id }),
      addQueryRun: (run) =>
        set((state) => ({
          queryRuns: [run, ...state.queryRuns].slice(0, 40),
          selectedQueryRunId: run.id,
        })),
      updateQueryRun: (id, patch) =>
        set((state) => ({
          queryRuns: state.queryRuns.map((run) => (run.id === id ? { ...run, ...patch } : run)),
        })),
      clearRuns: () => set({ queryRuns: [], selectedQueryRunId: undefined }),
    }),
    {
      name: "agentic-rag-console",
      partialize: (state) => ({
        documents: state.documents,
        selectedDocumentIds: state.selectedDocumentIds,
      }),
    },
  ),
);
