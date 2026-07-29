"use client";

import { CheckCircle2, Clock, MessageSquare, XCircle } from "lucide-react";

import { formatDateTime, formatLatency } from "@/lib/format";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

export function SessionRail() {
  const queryRuns = useConsoleStore((state) => state.queryRuns);
  const selectedQueryRunId = useConsoleStore((state) => state.selectedQueryRunId);
  const selectQueryRun = useConsoleStore((state) => state.selectQueryRun);

  return (
    <div className="surface-panel flex min-h-0 flex-1 flex-col">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-4 py-3.5">
        <div>
          <p className="text-[13px] font-semibold text-foreground">Sessions</p>
          <p className="mt-0.5 text-[11px] text-muted-foreground">
            This browser session
          </p>
        </div>
        <Badge variant="muted">{queryRuns.length}</Badge>
      </div>

      {/* Run list */}
      <div className="min-h-0 flex-1 overflow-y-auto p-3 space-y-2">
        {queryRuns.length ? (
          queryRuns.slice(0, 10).map((run, index) => {
            const isLatest = index === 0;
            return (
              <article
                key={run.id}
                onClick={() => selectQueryRun(run.id)}
                className={cn(
                  "cursor-pointer rounded-lg border px-3 py-2.5 transition-colors",
                  selectedQueryRunId === run.id
                    ? "border-primary/20 bg-primary/5"
                    : isLatest
                      ? "border-border bg-muted/30"
                      : "border-border bg-muted/20 hover:bg-muted/40",
                )}
              >
                {/* Top row */}
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-1.5">
                    {run.status === "completed" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-success" />
                    ) : run.status === "failed" ? (
                      <XCircle className="h-3.5 w-3.5 text-destructive" />
                    ) : (
                      <Clock className="h-3.5 w-3.5 text-warning animate-pulse" />
                    )}
                    <span className="text-[11px] text-muted-foreground">
                      {formatDateTime(run.startedAt)}
                    </span>
                  </div>
                  <Badge
                    variant={
                      run.status === "completed"
                        ? "success"
                        : run.status === "failed"
                          ? "destructive"
                          : "warning"
                    }
                  >
                    {run.status}
                  </Badge>
                </div>

                {/* Question */}
                <p className="line-clamp-2 text-[12px] leading-5 text-foreground">
                  {run.question}
                </p>

                {/* Footer */}
                <div className="mt-2 flex items-center justify-between text-[11px] text-muted-foreground">
                  <div className="flex items-center gap-1">
                    <MessageSquare className="h-3 w-3" />
                    <span>{run.responsePayload?.source_chunk_ids.length ?? 0} chunks</span>
                  </div>
                  <span className="font-mono">{formatLatency(run.latencyMs)}</span>
                </div>
              </article>
            );
          })
        ) : (
          <div className="flex min-h-[200px] flex-col items-center justify-center rounded-lg border border-dashed border-border px-6 text-center">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-muted">
              <MessageSquare className="h-4 w-4 text-muted-foreground" />
            </div>
            <p className="mt-3 text-[13px] font-medium text-foreground">No queries yet</p>
            <p className="mt-1 max-w-[180px] text-[12px] leading-5 text-muted-foreground">
              Execute a question to start tracking sessions.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
