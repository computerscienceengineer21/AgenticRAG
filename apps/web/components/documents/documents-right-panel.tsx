"use client";

import { CircleCheckBig, FileCode2, Info, FolderUp } from "lucide-react";
import Link from "next/link";

import { useConsoleStore } from "@/stores/console-store";
import { formatBytes } from "@/lib/format";
import { cn } from "@/lib/utils";

function StatRow({ label, value, accent }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="flex items-center justify-between px-5 py-3">
      <span className="text-[12px] text-muted-foreground">{label}</span>
      <span className={cn("text-[13px] font-semibold", accent ? "text-primary" : "text-foreground")}>
        {value}
      </span>
    </div>
  );
}

export function DocumentsRightPanel() {
  const documents = useConsoleStore((s) => s.documents);

  const indexed = documents.filter((d) => d.status === "indexed");
  const failed = documents.filter((d) => d.status === "failed");
  const totalSize = documents.reduce((s, d) => s + d.size, 0);
  const totalChunks = indexed.reduce((s, d) => s + (d.chunksCreated ?? 0), 0);

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto pb-4">
      {/* Guidance card */}
      <div className="surface-panel flex flex-col gap-4 p-5">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-primary/20 bg-primary/10 text-primary">
          <Info className="h-[18px] w-[18px]" />
        </div>
        <div>
          <p className="text-[13px] font-semibold text-foreground">Session-tracked registry</p>
          <p className="mt-1.5 text-[12px] leading-5 text-muted-foreground">
            Documents are tracked locally from successful ingest responses — no server-side listing
            API required. Use the{" "}
            <Link href="/playground" className="font-medium text-foreground underline-offset-2 hover:underline">
              Query Playground
            </Link>{" "}
            to upload; they appear here automatically.
          </p>
        </div>
        <div className="flex items-center gap-1.5 rounded-lg border border-border bg-muted px-3 py-2 text-[12px] text-muted-foreground">
          <FolderUp className="h-3.5 w-3.5 shrink-0" />
          <span>Upload via Playground</span>
        </div>
      </div>

      {/* Stats card */}
      <div className="surface-panel overflow-hidden">
        <div className="border-b border-border px-5 py-4">
          <p className="text-[13px] font-semibold text-foreground">Registry stats</p>
          <p className="mt-0.5 text-[12px] text-muted-foreground">Current session totals</p>
        </div>
        <div className="divide-y divide-border">
          <StatRow label="Total documents" value={String(documents.length)} />
          <StatRow label="Indexed" value={String(indexed.length)} accent />
          <StatRow label="Failed" value={String(failed.length)} />
          <StatRow label="Total size" value={totalSize ? formatBytes(totalSize) : "—"} />
          <StatRow label="Total chunks" value={totalChunks ? String(totalChunks) : "—"} />
        </div>
      </div>

      {/* File types breakdown */}
      {documents.length > 0 && (
        <div className="surface-panel overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <p className="text-[13px] font-semibold text-foreground">File types</p>
          </div>
          <div className="divide-y divide-border">
            {Array.from(
              documents.reduce((acc, d) => {
                const ext = d.name.split(".").pop()?.toUpperCase() ?? "OTHER";
                acc.set(ext, (acc.get(ext) ?? 0) + 1);
                return acc;
              }, new Map<string, number>()),
            ).map(([ext, count]) => (
              <div key={ext} className="flex items-center gap-3 px-5 py-3">
                <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded border border-border bg-muted">
                  <FileCode2 className="h-3 w-3 text-muted-foreground" />
                </div>
                <span className="flex-1 text-[12px] text-muted-foreground">.{ext.toLowerCase()}</span>
                <span className="text-[12px] font-medium text-foreground">{count}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Indexed indicator */}
      {indexed.length > 0 && (
        <div className="surface-panel p-4">
          <div className="flex items-center gap-2">
            <CircleCheckBig className="h-4 w-4 shrink-0 text-success" />
            <p className="text-[12px] font-medium text-foreground">
              {indexed.length} document{indexed.length !== 1 ? "s" : ""} ready for querying
            </p>
          </div>
          <p className="mt-1.5 pl-6 text-[11px] text-muted-foreground">
            Open the Query Playground to ask questions about your indexed sources.
          </p>
        </div>
      )}
    </div>
  );
}
