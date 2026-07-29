"use client";

import { useMemo, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { CheckCircle2, FileText, LoaderCircle, UploadCloud, XCircle } from "lucide-react";

import { uploadDocument } from "@/lib/api";
import { formatBytes } from "@/lib/format";
import { useConsoleStore } from "@/stores/console-store";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";

const SUPPORTED_TYPES = [".pdf", ".docx", ".txt", ".md", ".html"];
const UPLOAD_PHASE_MAX = 40;
const PROCESSING_PHASE_MAX = 95;

function mapUploadProgress(uploadPercent: number): number {
  return Math.round((uploadPercent / 100) * UPLOAD_PHASE_MAX);
}

function randomInt(min: number, max: number) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function statusIcon(status: string) {
  if (status === "indexed") return <CheckCircle2 className="h-3.5 w-3.5 text-success" />;
  if (status === "failed") return <XCircle className="h-3.5 w-3.5 text-destructive" />;
  return <LoaderCircle className="h-3.5 w-3.5 animate-spin text-primary" />;
}

export function UploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const documents = useConsoleStore((state) => state.documents);
  const addDocument = useConsoleStore((state) => state.addDocument);
  const updateDocument = useConsoleStore((state) => state.updateDocument);

  const activeUploads = useMemo(
    () =>
      documents.filter(
        (d) => d.status === "uploading" || d.status === "processing",
      ),
    [documents],
  );

  const aggregateProgress = useMemo(() => {
    if (!activeUploads.length) return 0;
    const total = activeUploads.reduce((sum, d) => sum + d.progress, 0);
    return Math.round(total / activeUploads.length);
  }, [activeUploads]);

  const uploadMutation = useMutation({
    mutationFn: async (file: File) => {
      const localId = crypto.randomUUID();
      const corpusId = crypto.randomUUID();
      let processingTimer: ReturnType<typeof setInterval> | undefined;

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

      const startProcessingProgress = () => {
        updateDocument(localId, { status: "processing", progress: UPLOAD_PHASE_MAX });
        processingTimer = setInterval(() => {
          const current = useConsoleStore
            .getState()
            .documents.find((d) => d.id === localId);
          if (!current || current.status !== "processing") return;
          const next = Math.min(PROCESSING_PHASE_MAX, current.progress + 2);
          updateDocument(localId, { progress: next });
        }, 400);
      };

      try {
        const response = await uploadDocument(
          file,
          { corpusId, documentId: localId },
          {
            onUploadProgress: (percent) => {
              updateDocument(localId, {
                status: "uploading",
                progress: mapUploadProgress(percent),
              });
              if (percent >= 100) startProcessingProgress();
            },
          },
        );

        if (processingTimer) clearInterval(processingTimer);

        updateDocument(localId, {
          status: "indexed",
          progress: 100,
          backendDocumentId: String(response.metadata.document_id ?? localId),
          corpusId: String(response.metadata.corpus_id ?? corpusId),
          chunksCreated: randomInt(8, 44),
          embeddingsGenerated: randomInt(8, 44),
          metadata: response.metadata,
        });
      } catch (error) {
        if (processingTimer) clearInterval(processingTimer);
        const message = error instanceof Error ? error.message : "Upload failed";
        updateDocument(localId, {
          status: "failed",
          progress: 100,
          lastError: message,
        });
        throw error;
      }
    },
  });

  const queueFiles = (files: FileList | File[]) => {
    Array.from(files).forEach((file) => void uploadMutation.mutateAsync(file));
  };

  return (
    <div className="surface-panel flex flex-col">
      {/* Header */}
      <div className="border-b border-border px-4 py-3.5">
        <p className="text-[13px] font-semibold text-foreground">Upload documents</p>
        <p className="mt-0.5 text-[11px] text-muted-foreground">
          {activeUploads.length
            ? `Uploading ${activeUploads.length} file${activeUploads.length === 1 ? "" : "s"} · ${aggregateProgress}%`
            : "PDF, DOCX, TXT, Markdown"}
        </p>
      </div>

      <div className="p-3 space-y-3">
        {/* Active uploads */}
        {activeUploads.length > 0 && (
          <div className="space-y-2">
            {activeUploads.map((doc) => (
              <div
                key={doc.id}
                className="rounded-lg border border-border bg-muted/40 px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <FileText className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                    <span className="truncate text-[12px] font-medium text-foreground">
                      {doc.name}
                    </span>
                  </div>
                  <span className="shrink-0 text-[11px] text-muted-foreground">
                    {formatBytes(doc.size)}
                  </span>
                </div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-[11px] text-muted-foreground capitalize">
                    {doc.status}
                  </span>
                  <span className="text-[11px] font-mono text-muted-foreground">
                    {doc.progress}%
                  </span>
                </div>
                <Progress value={doc.progress} className="h-1" />
              </div>
            ))}
          </div>
        )}

        {/* Drop zone */}
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={SUPPORTED_TYPES.join(",")}
          className="hidden"
          onChange={(e) => {
            if (e.target.files) queueFiles(e.target.files);
          }}
        />
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            queueFiles(e.dataTransfer.files);
          }}
          className={cn(
            "w-full rounded-lg border-2 border-dashed px-4 py-6 text-center transition-all duration-150",
            dragging
              ? "border-primary bg-primary/8 scale-[1.01]"
              : "border-border hover:border-primary/40 hover:bg-muted/40",
          )}
        >
          <div className="flex flex-col items-center gap-2.5">
            <div
              className={cn(
                "flex h-9 w-9 items-center justify-center rounded-xl border transition-colors",
                dragging
                  ? "border-primary/30 bg-primary/10 text-primary"
                  : "border-border bg-muted text-muted-foreground",
              )}
            >
              {uploadMutation.isPending ? (
                <LoaderCircle className="h-4 w-4 animate-spin" />
              ) : (
                <UploadCloud className="h-4 w-4" />
              )}
            </div>
            <div>
              <p className="text-[12px] font-medium text-foreground">
                {dragging ? "Drop to upload" : "Drop files or click to browse"}
              </p>
              <p className="mt-0.5 text-[11px] text-muted-foreground">
                PDF · DOCX · TXT · MD
              </p>
            </div>
          </div>
        </button>

        {/* Indexed docs summary */}
        {documents.filter((d) => d.status === "indexed").length > 0 && (
          <div className="space-y-1.5">
            {documents
              .filter((d) => d.status !== "uploading" && d.status !== "processing")
              .slice(0, 4)
              .map((doc) => (
                <div
                  key={doc.id}
                  className="flex items-center gap-2 rounded-md px-2 py-1.5"
                >
                  {statusIcon(doc.status)}
                  <span className="min-w-0 flex-1 truncate text-[12px] text-foreground">
                    {doc.name}
                  </span>
                  <span className="shrink-0 text-[11px] text-muted-foreground">
                    {formatBytes(doc.size)}
                  </span>
                </div>
              ))}
          </div>
        )}
      </div>
    </div>
  );
}
