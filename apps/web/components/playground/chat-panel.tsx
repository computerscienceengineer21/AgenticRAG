"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  BotMessageSquare,
  FileCode2,
  LoaderCircle,
  SendHorizonal,
  Sparkles,
} from "lucide-react";
import { toast } from "sonner";

import { executeQueryStream } from "@/lib/api";
import { createTimelineScheduler } from "@/lib/pipeline-steps";
import { selectRelevantConversationHistory } from "@/lib/query-history";
import { useConsoleStore } from "@/stores/console-store";
import type { DeepResearchMode, ResponseStyle } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Markdown } from "./markdown";
import { PresentationBlocks } from "./presentation";

const DEFAULT_PARAMS = {
  top_k: 8,
  include_debug: true,
  retrieval_strategy: "hybrid",
  rerank: true,
};

type MessageBubbleProps = {
  role: "user" | "assistant";
  content: string;
  isStreaming?: boolean;
  isError?: boolean;
};

function MessageBubble({ role, content, isStreaming, isError }: MessageBubbleProps) {
  if (role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-[13px] leading-6 text-primary-foreground">
          {content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-2.5">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-border bg-muted">
        <BotMessageSquare className="h-3.5 w-3.5 text-muted-foreground" />
      </div>
      <div
        className={cn(
          "max-w-[85%] rounded-2xl rounded-tl-sm border px-4 py-2.5 text-[13px] leading-6",
          isError
            ? "border-destructive/20 bg-destructive/5 text-destructive"
            : "border-border bg-card text-foreground",
        )}
      >
        {isStreaming ? (
          <div className="flex items-center gap-2">
            <span className="text-muted-foreground">Thinking</span>
            <span className="flex gap-1">
              {[0, 1, 2].map((i) => (
                <span
                  key={i}
                  className="inline-block h-1.5 w-1.5 rounded-full bg-primary/60"
                  style={{ animation: `pulse-dot 1.2s ease-in-out ${i * 0.2}s infinite` }}
                />
              ))}
            </span>
          </div>
        ) : (
          <Markdown content={content} />
        )}
      </div>
    </div>
  );
}

type SegmentedOption<T extends string> = {
  label: string;
  value: T;
  icon?: typeof Sparkles;
};

type SegmentedControlProps<T extends string> = {
  label: string;
  ariaLabel: string;
  options: ReadonlyArray<SegmentedOption<T>>;
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
  title?: string;
};

function SegmentedControl<T extends string>({
  label,
  ariaLabel,
  options,
  value,
  onChange,
  disabled,
  title,
}: SegmentedControlProps<T>) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-[11px] font-medium text-muted-foreground" title={title}>
        {label}
      </span>
      <div
        role="radiogroup"
        aria-label={ariaLabel}
        className="flex rounded-lg border border-border bg-muted p-0.5"
      >
        {options.map((option) => {
          const selected = value === option.value;
          const Icon = option.icon;
          return (
            <button
              key={option.value}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={disabled}
              onClick={() => onChange(option.value)}
              className={cn(
                "flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] transition-colors",
                selected
                  ? "bg-background font-medium text-foreground shadow-sm"
                  : "text-muted-foreground hover:text-foreground",
                "disabled:cursor-not-allowed disabled:opacity-50",
              )}
            >
              {Icon ? (
                <Icon
                  className={cn(
                    "h-3 w-3",
                    selected ? "text-primary" : "text-muted-foreground",
                  )}
                />
              ) : null}
              {option.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

const DEEP_RESEARCH_OPTIONS = [
  { label: "Auto", value: "auto" },
  { label: "Always", value: "always", icon: Sparkles },
  { label: "Deep only", value: "only", icon: Sparkles },
] as const satisfies ReadonlyArray<SegmentedOption<DeepResearchMode>>;

const RESPONSE_STYLE_OPTIONS = [
  { label: "Concise", value: "concise" },
  { label: "Detailed", value: "comprehensive" },
  { label: "Gen Z", value: "genz" },
] as const satisfies ReadonlyArray<SegmentedOption<ResponseStyle>>;

export function ChatPanel() {
  const [input, setInput] = useState("");
  const [responseStyle, setResponseStyle] = useState<ResponseStyle>("concise");
  const [deepMode, setDeepMode] = useState<DeepResearchMode>("auto");
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const documents = useConsoleStore((s) => s.documents);
  const selectedDocumentIds = useConsoleStore((s) => s.selectedDocumentIds);
  const queryRuns = useConsoleStore((s) => s.queryRuns);
  const selectedQueryRunId = useConsoleStore((s) => s.selectedQueryRunId);
  const addQueryRun = useConsoleStore((s) => s.addQueryRun);
  const updateQueryRun = useConsoleStore((s) => s.updateQueryRun);
  const selectQueryRun = useConsoleStore((s) => s.selectQueryRun);


  const scopedDocuments = useMemo(
    () => documents.filter((d) => selectedDocumentIds.includes(d.id)),
    [documents, selectedDocumentIds],
  );

  // Oldest-first for chat display
  const messages = useMemo(() => [...queryRuns].reverse(), [queryRuns]);

  const latestRun = queryRuns[0];
  const running = latestRun?.status === "running";

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [queryRuns.length, running]);

  const queryMutation = useMutation({
    mutationFn: async ({
      question,
      responseStyle: selectedResponseStyle,
      deepResearchMode,
    }: {
      question: string;
      responseStyle: ResponseStyle;
      deepResearchMode: DeepResearchMode;
    }) => {
      const startedAt = new Date();
      const runId = crypto.randomUUID();
      const documentIds = scopedDocuments.map(
        (d) => d.backendDocumentId ?? d.id,
      );
      const singleScoped = scopedDocuments.length === 1 ? scopedDocuments[0] : undefined;
      const sessionId =
        documentIds.length === 1
          ? documentIds[0]
          : documentIds.length > 1
            ? [...documentIds].sort().join(":")
            : undefined;
      // "auto" leaves the backend's own escalation triggers in charge; "always"
      // forces the multi-hop path after the single pass; "only" skips the single
      // pass and answers with deep research directly.
      const parameters =
        deepResearchMode === "auto"
          ? DEFAULT_PARAMS
          : { ...DEFAULT_PARAMS, deep_research: { mode: deepResearchMode } };
      const payload = {
        query: question,
        parameters,
        response_style: selectedResponseStyle,
        corpus_id: singleScoped?.corpusId,
        document_ids: documentIds.length ? documentIds : undefined,
        session_id: sessionId,
        conversation_history: selectRelevantConversationHistory(
          question,
          queryRuns,
          documentIds.length ? documentIds : undefined,
        ),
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
      } catch (err) {
        const message = err instanceof Error ? err.message : "Query failed";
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
        toast.error("Query failed", { description: message });
        throw err;
      }
    },
  });

  const submit = () => {
    const q = input.trim();
    if (!q || running) return;
    setInput("");
    // Reset textarea height
    if (textareaRef.current) textareaRef.current.style.height = "auto";
    void queryMutation.mutateAsync({
      question: q,
      responseStyle,
      deepResearchMode: deepMode,
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const handleInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    // Auto-resize
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  };

  const hasDocuments = documents.filter((d) => d.status === "indexed").length > 0;

  return (
    <div className="surface-panel flex h-full min-h-0 flex-col overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-5 py-3.5">
        <p className="text-[13px] font-semibold text-foreground">Chat</p>
        {scopedDocuments.length > 0 ? (
          <div className="flex items-center gap-1.5 rounded-full border border-primary/20 bg-primary/8 px-2.5 py-1">
            <FileCode2 className="h-3 w-3 text-primary" />
            <span className="max-w-[160px] truncate text-[11px] font-medium text-primary">
              {scopedDocuments.length === 1
                ? scopedDocuments[0].name
                : `${scopedDocuments.length} sources scoped`}
            </span>
          </div>
        ) : (
          <span className="rounded-full border border-border bg-muted px-2.5 py-1 text-[11px] text-muted-foreground">
            All sources in scope
          </span>
        )}
      </div>

      {/* Messages */}
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-border bg-muted">
              <BotMessageSquare className="h-6 w-6 text-muted-foreground" />
            </div>
            <p className="mt-4 text-[14px] font-medium text-foreground">
              Ask anything about your sources
            </p>
            <p className="mt-1.5 max-w-xs text-[12px] leading-5 text-muted-foreground">
              {hasDocuments
                ? "Your documents are ready. Type a question below to get a grounded answer with citations."
                : "Upload a document in the Sources panel on the left, then ask a question."}
            </p>

            {/* Starter prompts */}
            {hasDocuments && (
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {[
                  "Summarize the key points",
                  "List the main topics",
                  "What are the conclusions?",
                ].map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => { setInput(prompt); textareaRef.current?.focus(); }}
                    className="rounded-full border border-border bg-muted px-3 py-1.5 text-[12px] text-muted-foreground transition-colors hover:border-primary/30 hover:bg-primary/8 hover:text-primary"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-5">
            {messages.map((run) => (
              <div
                key={run.id}
                onClick={() => selectQueryRun(run.id)}
                className={cn(
                  "space-y-3 rounded-2xl px-2 py-1 transition-colors",
                  selectedQueryRunId === run.id ? "bg-primary/5" : "hover:bg-muted/30",
                )}
              >
                {/* User message */}
                <MessageBubble role="user" content={run.question} />

                {/* AI response */}
                {run.status === "running" ? (
                  <MessageBubble role="assistant" content="" isStreaming />
                ) : run.status === "failed" ? (
                  <MessageBubble
                    role="assistant"
                    content={run.error ?? "Something went wrong. Please try again."}
                    isError
                  />
                ) : run.answer ? (
                  <div className="space-y-2">
                    <MessageBubble role="assistant" content={run.answer} />
                    {/* Structured blocks, when the planner judged the answer worth
                        showing. Indented to the bubble, and always in addition to
                        the prose above — never instead of it. */}
                    {run.responsePayload?.presentation ? (
                      <div className="ml-9">
                        <PresentationBlocks
                          presentation={run.responsePayload.presentation}
                        />
                      </div>
                    ) : null}
                    {/* Citations summary */}
                    {(run.responsePayload?.source_chunk_ids?.length ?? 0) > 0 && (
                      <div className="ml-9 flex items-center gap-1.5 text-[11px] text-muted-foreground">
                        <FileCode2 className="h-3 w-3" />
                        <span>
                          {run.responsePayload!.source_chunk_ids.length} source chunk
                          {run.responsePayload!.source_chunk_ids.length !== 1 ? "s" : ""}
                          {run.latencyMs != null && ` · ${(run.latencyMs / 1000).toFixed(2)}s`}
                        </span>
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Input */}
      <div className="border-t border-border p-4">
        {/* Controls — one row; wraps only if the panel gets very narrow */}
        <div className="mb-2.5 flex flex-wrap items-center gap-x-5 gap-y-2">
          <SegmentedControl
            label="Deep research"
            ariaLabel="Deep research mode"
            title="Deep research decomposes the question and retrieves over several hops. Auto engages it only when the first answer falls short."
            options={DEEP_RESEARCH_OPTIONS}
            value={deepMode}
            onChange={setDeepMode}
            disabled={running}
          />
          <SegmentedControl
            label="Answer style"
            ariaLabel="Answer style"
            options={RESPONSE_STYLE_OPTIONS}
            value={responseStyle}
            onChange={setResponseStyle}
            disabled={running}
          />
        </div>
        <div
          className={cn(
            "flex items-end gap-2 rounded-xl border bg-muted/40 px-3 py-2 transition-colors",
            "focus-within:border-primary/40 focus-within:bg-background",
          )}
        >
          <textarea
            ref={textareaRef}
            value={input}
            onChange={handleInput}
            onKeyDown={handleKeyDown}
            placeholder={
              hasDocuments
                ? "Ask a question about your sources…"
                : "Upload a source first, then ask a question…"
            }
            disabled={running}
            rows={1}
            className="min-h-[24px] flex-1 resize-none bg-transparent py-1 text-[13px] leading-6 text-foreground placeholder:text-muted-foreground focus:outline-none disabled:opacity-50"
          />
          <button
            type="button"
            onClick={submit}
            disabled={!input.trim() || running}
            className={cn(
              "mb-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg transition-all",
              input.trim() && !running
                ? "bg-primary text-primary-foreground hover:bg-primary/90"
                : "bg-muted text-muted-foreground",
            )}
          >
            {running ? (
              <LoaderCircle className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <SendHorizonal className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
        <p className="mt-2 text-center text-[10px] text-muted-foreground">
          Press <kbd className="rounded border border-border bg-muted px-1 font-mono text-[10px]">Enter</kbd> to send · <kbd className="rounded border border-border bg-muted px-1 font-mono text-[10px]">Shift+Enter</kbd> for new line
        </p>
      </div>
    </div>
  );
}
