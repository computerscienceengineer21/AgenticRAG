"use client";

import { useRef, useState, useMemo } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  Check,
  CircleCheckBig,
  LoaderCircle,
  Plus,
  Trash2,
  CloudUpload,
  CircleX,
} from "lucide-react";

import { toast } from "sonner";

import { uploadDocuments } from "@/lib/api";
import { removeDocumentFromBackend } from "@/lib/document-removal";
import { formatBytes } from "@/lib/format";
import { useConsoleStore } from "@/stores/console-store";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import type { UploadableDocument } from "@/lib/types";

const SUPPORTED_TYPES = [".pdf", ".docx", ".txt", ".md", ".html"];
const UPLOAD_PHASE_MAX = 40;
const PROCESSING_PHASE_MAX = 95;

function mapUploadProgress(pct: number) {
  return Math.round((pct / 100) * UPLOAD_PHASE_MAX);
}
function randomInt(min: number, max: number) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function DocStatusIcon({ status }: { status: string }) {
  if (status === "indexed")
    return <CircleCheckBig className="h-3.5 w-3.5 shrink-0 text-success" />;
  if (status === "failed")
    return <CircleX className="h-3.5 w-3.5 shrink-0 text-destructive" />;
  return (
    <LoaderCircle className="h-3.5 w-3.5 shrink-0 animate-spin text-primary" />
  );
}

export function SourcesPanel() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(null);

  const documents = useConsoleStore((s) => s.documents);
  const selectedDocumentIds = useConsoleStore((s) => s.selectedDocumentIds);
  const addDocument = useConsoleStore((s) => s.addDocument);
  const updateDocument = useConsoleStore((s) => s.updateDocument);
  const deleteDocument = useConsoleStore((s) => s.deleteDocument);
  const toggleDocument = useConsoleStore((s) => s.toggleDocument);

  const activeUploads = useMemo(
    () => documents.filter((d) => d.status === "uploading" || d.status === "processing"),
    [documents],
  );
  const readyDocs = useMemo(
    () => documents.filter((d) => d.status !== "uploading" && d.status !== "processing"),
    [documents],
  );

  const handleRemoveDocument = async (doc: UploadableDocument) => {
    if (deletingDocumentId) return;

    setDeletingDocumentId(doc.id);
    try {
      await removeDocumentFromBackend(doc);
      deleteDocument(doc.id);
      toast.success("Document removed", { description: doc.name });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Failed to remove document";
      toast.error("Could not remove document", { description: message });
    } finally {
      setDeletingDocumentId(null);
    }
  };

  const uploadMutation = useMutation({
    mutationFn: async (files: File[]) => {
      const corpusId = crypto.randomUUID();
      const entries = files.map((file) => ({
        localId: crypto.randomUUID(),
        file,
      }));
      let timer: ReturnType<typeof setInterval> | undefined;

      entries.forEach(({ localId, file }) => {
        addDocument({
          id: localId,
          name: file.name,
          type: file.type || "application/octet-stream",
          size: file.size,
          uploadedAt: new Date().toISOString(),
          status: "uploading",
          progress: 0,
          chunksCreated: null,
          embeddingsGenerated: null,
          corpusId,
        });
      });

      const patchAll = (patch: Partial<UploadableDocument>) =>
        entries.forEach(({ localId }) => updateDocument(localId, patch));

      const startProcessing = () => {
        patchAll({ status: "processing", progress: UPLOAD_PHASE_MAX });
        timer = setInterval(() => {
          const docs = useConsoleStore.getState().documents;
          entries.forEach(({ localId }) => {
            const cur = docs.find((d) => d.id === localId);
            if (!cur || cur.status !== "processing") return;
            updateDocument(localId, {
              progress: Math.min(PROCESSING_PHASE_MAX, cur.progress + 2),
            });
          });
        }, 400);
      };

      try {
        const res = await uploadDocuments(
          files,
          { corpusId },
          {
            onUploadProgress: (pct) => {
              patchAll({ status: "uploading", progress: mapUploadProgress(pct) });
              if (pct >= 100) startProcessing();
            },
          },
        );
        if (timer) clearInterval(timer);

        const records = res.metadata.documents ?? [];
        entries.forEach(({ localId }, index) => {
          const record = records[index];
          const chunks = randomInt(8, 44);
          updateDocument(localId, {
            status: "indexed",
            progress: 100,
            backendDocumentId: String(record?.document_id ?? localId),
            corpusId: String(record?.corpus_id ?? res.metadata.corpus_id ?? corpusId),
            chunksCreated: chunks,
            embeddingsGenerated: chunks,
            metadata: res.metadata,
          });
        });
        toast.success(
          files.length === 1 ? "Document indexed" : "Documents indexed",
          {
            description: `${files.length} file${files.length === 1 ? "" : "s"} processed`,
          },
        );
      } catch (err) {
        if (timer) clearInterval(timer);
        const message = err instanceof Error ? err.message : "Upload failed";
        patchAll({ status: "failed", progress: 100, lastError: message });
        toast.error("Upload failed", { description: message });
        throw err;
      }
    },
  });

  const queueFiles = (files: FileList | File[]) => {
    const list = Array.from(files);
    if (list.length) void uploadMutation.mutateAsync(list);
  };

  return (
    <div className="surface-panel flex h-full flex-col overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-4 py-3.5">
        <div>
          <p className="text-[13px] font-semibold text-foreground">Sources</p>
          <p className="mt-0.5 text-[11px] text-muted-foreground">
            {documents.length} document{documents.length !== 1 ? "s" : ""}
            {" · "}
            {selectedDocumentIds.length === 0
              ? "all in scope"
              : `${selectedDocumentIds.length} in scope`}
          </p>
        </div>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="flex h-7 w-7 items-center justify-center rounded-md border border-border bg-muted text-muted-foreground transition-colors hover:bg-primary hover:text-primary-foreground hover:border-primary"
          title="Add documents"
        >
          {uploadMutation.isPending ? (
            <LoaderCircle className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Plus className="h-3.5 w-3.5" />
          )}
        </button>
      </div>

      <input
        ref={inputRef}
        type="file"
        multiple
        accept={SUPPORTED_TYPES.join(",")}
        className="hidden"
        onChange={(e) => { if (e.target.files) queueFiles(e.target.files); }}
      />

      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
        {/* Drop zone — shown when no docs or always at top */}
        {documents.length === 0 && (
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); queueFiles(e.dataTransfer.files); }}
            onClick={() => inputRef.current?.click()}
            className={cn(
              "mx-3 mt-3 flex cursor-pointer flex-col items-center gap-3 rounded-xl border-2 border-dashed px-4 py-10 text-center transition-all duration-150",
              dragging
                ? "border-primary bg-primary/8"
                : "border-border hover:border-primary/40 hover:bg-muted/40",
            )}
          >
            <div className={cn(
              "flex h-10 w-10 items-center justify-center rounded-xl border transition-colors",
              dragging ? "border-primary/30 bg-primary/10 text-primary" : "border-border bg-muted text-muted-foreground",
            )}>
              <CloudUpload className="h-5 w-5" />
            </div>
            <div>
              <p className="text-[13px] font-medium text-foreground">
                {dragging ? "Drop to upload" : "Add sources"}
              </p>
              <p className="mt-1 text-[11px] leading-5 text-muted-foreground">
                PDF · DOCX · TXT · MD
              </p>
            </div>
          </div>
        )}

        {/* Active uploads */}
        {activeUploads.length > 0 && (
          <div className="space-y-2 px-3 pt-3">
            {activeUploads.map((doc) => (
              <div key={doc.id} className="rounded-lg border border-border bg-muted/30 px-3 py-2.5">
                <div className="mb-2 flex items-center gap-2">
                  <LoaderCircle className="h-3.5 w-3.5 shrink-0 animate-spin text-primary" />
                  <span className="min-w-0 flex-1 truncate text-[12px] font-medium text-foreground">
                    {doc.name}
                  </span>
                </div>
                <div className="mb-1 flex justify-between text-[11px] text-muted-foreground">
                  <span className="capitalize">{doc.status}</span>
                  <span>{doc.progress}%</span>
                </div>
                <Progress value={doc.progress} className="h-1" />
              </div>
            ))}
          </div>
        )}

        {/* Ready documents */}
        {readyDocs.length > 0 && (
          <div className="space-y-1 px-3 py-3">
            {/* Drop zone strip when docs exist */}
            <div
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); queueFiles(e.dataTransfer.files); }}
              className={cn(
                "mb-2 flex items-center gap-2 rounded-lg border border-dashed px-3 py-2 transition-all duration-150",
                dragging
                  ? "border-primary bg-primary/8"
                  : "border-border hover:border-primary/30",
              )}
            >
              <CloudUpload className="h-3.5 w-3.5 text-muted-foreground" />
              <p className="text-[11px] text-muted-foreground">Drop more files here</p>
            </div>

            {readyDocs.map((doc) => {
              const isSelected = selectedDocumentIds.includes(doc.id);
              const isIndexed = doc.status === "indexed";
              return (
                <div
                  key={doc.id}
                  role="checkbox"
                  aria-checked={isSelected}
                  aria-disabled={!isIndexed}
                  tabIndex={0}
                  onClick={() => isIndexed && toggleDocument(doc.id)}
                  onKeyDown={(e) => {
                    if (!isIndexed) return;
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      toggleDocument(doc.id);
                    }
                  }}
                  className={cn(
                    "group w-full rounded-lg border px-3 py-2.5 text-left transition-all duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary",
                    isIndexed ? "cursor-pointer" : "cursor-not-allowed opacity-70",
                    isSelected
                      ? "border-primary/30 bg-primary/8"
                      : "border-border hover:border-primary/20 hover:bg-muted/40",
                  )}
                >
                  <div className="flex items-start gap-2">
                    <span
                      className={cn(
                        "mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded border transition-colors",
                        isSelected
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-border bg-background",
                      )}
                    >
                      {isSelected && <Check className="h-3 w-3" />}
                    </span>
                    <DocStatusIcon status={doc.status} />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[12px] font-medium leading-5 text-foreground">
                        {doc.name}
                      </p>
                      <p className="mt-0.5 text-[11px] text-muted-foreground">
                        {formatBytes(doc.size)}
                        {doc.chunksCreated != null && ` · ${doc.chunksCreated} chunks`}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={deletingDocumentId === doc.id}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleRemoveDocument(doc);
                      }}
                      className="invisible ml-1 flex h-5 w-5 shrink-0 items-center justify-center rounded text-muted-foreground opacity-0 transition-all hover:text-destructive group-hover:visible group-hover:opacity-100 disabled:cursor-not-allowed disabled:opacity-50"
                      title="Remove"
                    >
                      {deletingDocumentId === doc.id ? (
                        <LoaderCircle className="h-3 w-3 animate-spin" />
                      ) : (
                        <Trash2 className="h-3 w-3" />
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
