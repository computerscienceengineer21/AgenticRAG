"use client";

import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import Editor from "@monaco-editor/react";
import { FileText, LoaderCircle, Play, Sparkles } from "lucide-react";

import { executeQueryStream } from "@/lib/api";
import { executeQuery } from "@/lib/api";
import { formatLatency } from "@/lib/format";
import { createTimelineScheduler } from "@/lib/pipeline-steps";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

const defaultParameters = {
  top_k: 8,
  include_debug: true,
  retrieval_strategy: "hybrid",
  rerank: true,
};

export function QueryComposer() {
  const [question, setQuestion] = useState(
    "Summarize the uploaded documents and list the strongest supporting citations.",
  );
  const [parametersText, setParametersText] = useState(
    JSON.stringify(defaultParameters, null, 2),
  );

  const documents = useConsoleStore((s) => s.documents);
  const selectedDocumentIds = useConsoleStore((s) => s.selectedDocumentIds);
  const toggleDocument = useConsoleStore((s) => s.toggleDocument);
  const addQueryRun = useConsoleStore((s) => s.addQueryRun);
  const updateQueryRun = useConsoleStore((s) => s.updateQueryRun);
  const latestRun = useConsoleStore((s) => s.queryRuns[0]);
  const queryRuns = useConsoleStore((s) => s.queryRuns);

  const scopedDocuments = useMemo(
    () => documents.filter((d) => selectedDocumentIds.includes(d.id)),
    [documents, selectedDocumentIds],
  );

  const queryMutation = useMutation({
    mutationFn: async () => {
      const parameters = JSON.parse(parametersText) as Record<string, unknown>;
      const startedAt = new Date();
      const runId = crypto.randomUUID();
      const documentIds = scopedDocuments.map((d) => d.backendDocumentId ?? d.id);
      const singleScoped =
        scopedDocuments.length === 1 ? scopedDocuments[0] : undefined;
      const payload = {
        query: question,
        parameters,
        response_style: "concise" as const,
        corpus_id: singleScoped?.corpusId,
        document_ids: documentIds.length ? documentIds : undefined,
      };

      addQueryRun({
        id: runId,
        question,
        startedAt: startedAt.toISOString(),
        status: "running",
        corpusId: payload.corpus_id,
        documentId: documentIds[0],
        parameters,
        requestPayload: payload,
        steps: [],
      });

      const scheduler = createTimelineScheduler((steps) =>
        updateQueryRun(runId, { steps }),
      );

      try {
        const response = await executeQueryStream(payload, {
          onEvent: (event) => {
            if (event.type === "step_start" || event.type === "step_complete") {
              scheduler.push(event);
            }
          },
        });
        const steps = await scheduler.finish();
        const latencyMs = Date.now() - startedAt.getTime();

        updateQueryRun(runId, {
          finishedAt: new Date().toISOString(),
          latencyMs,
          status: "completed",
          responsePayload: response,
          answer: response.response,
          steps,
        });
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Query failed";
        const latencyMs = Date.now() - startedAt.getTime();
        const steps = await scheduler.finish();
        const failedSteps = steps.map((step) =>
          step.status === "active" ? { ...step, status: "failed" as const } : step,
        );
        updateQueryRun(runId, {
          finishedAt: new Date().toISOString(),
          latencyMs,
          status: "failed",
          error: message,
          steps: failedSteps,
        });
        throw error;
      }
    },
  });

  const running =
    queryMutation.isPending || latestRun?.status === "running";

  return (
    <div className="surface-panel flex h-full min-h-0 flex-col">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-5 py-4">
        <div>
          <p className="text-[14px] font-semibold text-foreground">Conversation</p>
          <p className="mt-0.5 text-[12px] text-muted-foreground">
            Draft a question and inspect the grounded response.
          </p>
        </div>
        {scopedDocuments.length > 0 ? (
          <Badge variant="default">
            {scopedDocuments.length === 1
              ? scopedDocuments[0].name
              : `${scopedDocuments.length} sources`}
          </Badge>
        ) : (
          <Badge variant="muted">All sources</Badge>
        )}
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-5">
        {/* Prompt area */}
        <div className="shrink-0 rounded-xl border border-border bg-muted/30">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
            <div className="flex items-center gap-2">
              <Sparkles className="h-3.5 w-3.5 text-primary" />
              <span className="font-mono text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
                Prompt
              </span>
            </div>
          </div>
          <div className="p-3">
            <Textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className="min-h-[100px] resize-none border-0 bg-transparent p-1 text-[13px] leading-6 focus-visible:ring-0"
              placeholder="Ask a question about your documents…"
            />
          </div>
        </div>

        {/* Execute button */}
        <Button
          onClick={() => void queryMutation.mutateAsync()}
          disabled={running || !question.trim()}
          className="shrink-0 w-full gap-2 font-medium"
        >
          {running ? (
            <LoaderCircle className="h-4 w-4 animate-spin" />
          ) : (
            <Play className="h-4 w-4" />
          )}
          {running ? "Running query…" : "Execute query"}
        </Button>

        {/* Response */}
        <div className="shrink-0 rounded-xl border border-border bg-muted/30">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
            <span className="font-mono text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
              Response
            </span>
            <span className="text-[11px] text-muted-foreground">
              {running ? (
                <span className="flex items-center gap-1.5">
                  <LoaderCircle className="h-3 w-3 animate-spin text-primary" />
                  Generating…
                </span>
              ) : (
                formatLatency(latestRun?.latencyMs)
              )}
            </span>
          </div>
          <ScrollArea className="max-h-[220px]">
            <div className="p-4">
              {running ? (
                <div className="space-y-2.5">
                  <div className="skeleton h-3.5 rounded" />
                  <div className="skeleton h-3.5 rounded" />
                  <div className="skeleton h-3.5 w-3/4 rounded" />
                </div>
              ) : (
                <p className="whitespace-pre-wrap text-[13px] leading-6 text-foreground">
                  {latestRun?.answer ??
                    "No queries yet. Execute a prompt above to inspect the grounded answer."}
                </p>
              )}
            </div>
          </ScrollArea>
        </div>

        {/* Document scope */}
        <div className="shrink-0 rounded-xl border border-border bg-muted/30">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
            <span className="font-mono text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
              Scope
            </span>
            <Badge variant="muted">{documents.length} docs</Badge>
          </div>
          <div className="p-3 space-y-1.5">
            {documents.length ? (
              documents.map((doc) => {
                const isSelected = selectedDocumentIds.includes(doc.id);
                return (
                  <button
                    key={doc.id}
                    type="button"
                    onClick={() => toggleDocument(doc.id)}
                    className={cn(
                      "flex w-full items-center gap-2.5 rounded-lg border px-3 py-2.5 text-left transition-all duration-150",
                      isSelected
                        ? "border-primary/25 bg-primary/8"
                        : "border-border hover:border-primary/20 hover:bg-muted/60",
                    )}
                  >
                    <FileText
                      className={cn(
                        "h-3.5 w-3.5 shrink-0",
                        isSelected ? "text-primary" : "text-muted-foreground",
                      )}
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[12px] font-medium text-foreground">
                        {doc.name}
                      </p>
                      <p className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground">
                        {doc.corpusId}
                      </p>
                    </div>
                    {isSelected && (
                      <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />
                    )}
                  </button>
                );
              })
            ) : (
              <div className="rounded-lg border border-dashed border-border px-4 py-6 text-center">
                <p className="text-[12px] text-muted-foreground">
                  Upload a document to begin.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Params JSON editor */}
        <div className="shrink-0 rounded-xl border border-border bg-muted/30">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
            <span className="font-mono text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
              Params
            </span>
            <span className="text-[11px] text-muted-foreground">JSON</span>
          </div>
          <div className="overflow-hidden rounded-b-xl">
            <Editor
              height="148px"
              defaultLanguage="json"
              theme="vs-dark"
              value={parametersText}
              onChange={(value) => setParametersText(value ?? "{}")}
              options={{
                minimap: { enabled: false },
                fontSize: 12,
                fontFamily: "JetBrains Mono",
                scrollBeyondLastLine: false,
                wordWrap: "off",
                scrollbar: { horizontal: "auto", vertical: "auto" },
                lineNumbers: "off",
                padding: { top: 12, bottom: 12 },
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
