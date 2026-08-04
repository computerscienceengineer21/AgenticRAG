"use client";

import { useEffect, useMemo, useState } from "react";
import { Check, ChevronLeft, ChevronRight, Copy, ScanText } from "lucide-react";

import { buildStepDetailIndex, resolveStepSections } from "@/lib/step-details";
import { formatLatency } from "@/lib/format";
import type {
  ExecutionDebug,
  PipelineStep,
  StepDetailSection,
} from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";

type StepDetailDialogProps = {
  steps: PipelineStep[];
  index: number;
  debug?: ExecutionDebug | null;
  onIndexChange: (next: number) => void;
  onClose: () => void;
};

function statusVariant(
  status: PipelineStep["status"],
): "success" | "destructive" | "warning" | "muted" {
  if (status === "done") return "success";
  if (status === "failed") return "destructive";
  if (status === "active") return "warning";
  return "muted";
}

function SectionShell({
  title,
  meta,
  children,
}: {
  title: string;
  meta?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-lg border border-border bg-muted/30 px-4 py-3">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
          {title}
        </h3>
        {meta ? (
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground">
            {meta}
          </span>
        ) : null}
      </div>
      <div className="mt-2.5">{children}</div>
    </section>
  );
}

/** Copies the block's text so a prompt or SQL statement can be run elsewhere. */
function CopyButton({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);

  return (
    <Button
      variant="ghost"
      size="sm"
      type="button"
      onClick={() => {
        void navigator.clipboard?.writeText(value).then(() => setCopied(true));
      }}
    >
      {copied ? (
        <Check className="h-3.5 w-3.5" aria-hidden="true" />
      ) : (
        <Copy className="h-3.5 w-3.5" aria-hidden="true" />
      )}
      {copied ? "Copied" : "Copy"}
    </Button>
  );
}

function TruncationNote({ shown }: { shown: boolean }) {
  if (!shown) return null;
  return (
    <p className="mt-2 text-[11px] italic text-muted-foreground">
      Truncated — the full value was too large to send to the browser.
    </p>
  );
}

function SectionBody({ section }: { section: StepDetailSection }) {
  if (section.kind === "kv") {
    return (
      <dl className="grid gap-1.5">
        {(section.items ?? []).map((item) => (
          <div key={item.label} className="flex gap-3 text-[12px] leading-5">
            <dt className="w-44 shrink-0 text-muted-foreground">{item.label}</dt>
            <dd className="min-w-0 flex-1 break-words text-foreground">{item.value}</dd>
          </div>
        ))}
      </dl>
    );
  }

  if (section.kind === "table") {
    // A step that returned nothing still has something to say — an empty
    // bordered box would read as a rendering bug rather than an outcome.
    if (!section.rows?.length && section.empty_note) {
      return (
        <p className="rounded-md border border-dashed border-border bg-background/40 px-3 py-2.5 text-[12px] leading-5 text-muted-foreground">
          {section.empty_note}
        </p>
      );
    }
    return (
      <>
        {/* Scrolls in both axes inside the block, so a wide sample table never
            pushes the dialog sideways nor crowds out the sections below it. */}
        <div className="max-h-[320px] overflow-auto rounded-md border border-border bg-background/60">
          {/* `w-max min-w-full`, not `w-full`: cells are nowrap, so the table
              must be free to exceed the wrapper for the wrapper to scroll. */}
          <table className="w-max min-w-full border-collapse text-left text-[12px]">
            <thead>
              <tr>
                {(section.columns ?? []).map((column) => (
                  <th
                    key={column}
                    className="whitespace-nowrap border-b border-border px-3 py-2 font-medium text-muted-foreground"
                  >
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(section.rows ?? []).map((row, rowIndex) => (
                <tr key={rowIndex} className="border-b border-border/50 last:border-0">
                  {row.map((cell, cellIndex) => (
                    <td
                      key={cellIndex}
                      className="whitespace-nowrap px-3 py-1.5 font-mono text-foreground"
                    >
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <TruncationNote shown={Boolean(section.truncated)} />
      </>
    );
  }

  if (section.kind === "chunks") {
    return (
      <div className="space-y-2">
        {(section.chunks ?? []).map((chunk, rank) => (
          <details
            key={`${chunk.id}-${rank}`}
            className="group rounded-md border border-border bg-background/60 open:border-primary/20 open:bg-primary/5"
          >
            <summary className="flex cursor-pointer list-none items-center gap-3 px-3 py-2">
              <ScanText className="h-3.5 w-3.5 shrink-0 text-primary" aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <p className="truncate text-[12px] text-foreground">
                  {chunk.content.replace(/\s+/g, " ").trim() || "No preview available"}
                </p>
                <div className="mt-0.5 flex gap-3 font-mono text-[11px] text-muted-foreground">
                  <span>#{rank + 1}</span>
                  {chunk.score != null ? <span>score {chunk.score}</span> : null}
                  {chunk.page_start != null ? <span>page {chunk.page_start}</span> : null}
                  {chunk.filename ? <span className="truncate">{chunk.filename}</span> : null}
                </div>
              </div>
            </summary>
            <div className="border-t border-border px-3 pb-3 pt-2">
              <p className="whitespace-pre-wrap break-words text-[12px] leading-6 text-foreground">
                {chunk.content || "No content returned for this chunk."}
              </p>
              <p className="mt-2 font-mono text-[11px] text-muted-foreground">
                chunk {chunk.id}
                {chunk.document_id ? ` · document ${chunk.document_id}` : ""}
              </p>
              <TruncationNote shown={Boolean(chunk.truncated)} />
            </div>
          </details>
        ))}
        <TruncationNote shown={Boolean(section.truncated)} />
      </div>
    );
  }

  // text and code differ only in emphasis; both are pre-wrapped monospace.
  return (
    <>
      <pre
        className={cn(
          "max-h-[420px] overflow-auto whitespace-pre-wrap break-words rounded-md px-3 py-2 font-mono text-[12px] leading-6 text-foreground",
          section.kind === "code"
            ? "border border-border bg-background/60"
            : "bg-background/40",
        )}
      >
        {section.content}
      </pre>
      <TruncationNote shown={Boolean(section.truncated)} />
    </>
  );
}

/**
 * Full detail for one pipeline step, with keyboard traversal to its neighbours.
 *
 * Radix's Dialog supplies Esc-to-close, the ✕ button, the focus trap and scroll
 * lock; only prev/next traversal is added here.
 */
export function StepDetailDialog({
  steps,
  index,
  debug,
  onIndexChange,
  onClose,
}: StepDetailDialogProps) {
  const step = steps[index];
  const detailIndex = useMemo(() => buildStepDetailIndex(debug), [debug]);
  const sections = useMemo(
    () => (step ? resolveStepSections(step, detailIndex, debug) : []),
    [step, detailIndex, debug],
  );

  if (!step) return null;

  const recorded = detailIndex.get(step.id);
  const hasPrev = index > 0;
  const hasNext = index < steps.length - 1;

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="flex max-h-[85vh] flex-col overflow-hidden p-0"
        onKeyDown={(event) => {
          // Typing targets take precedence — the dialog has none today, but a
          // future filter box would otherwise lose its caret keys.
          const target = event.target as HTMLElement | null;
          if (
            target &&
            (target.tagName === "INPUT" ||
              target.tagName === "TEXTAREA" ||
              target.isContentEditable)
          ) {
            return;
          }
          if (event.key === "ArrowUp" || event.key === "ArrowLeft") {
            if (!hasPrev) return;
            event.preventDefault();
            onIndexChange(index - 1);
          } else if (event.key === "ArrowDown" || event.key === "ArrowRight") {
            if (!hasNext) return;
            event.preventDefault();
            onIndexChange(index + 1);
          }
        }}
      >
        <DialogHeader className="shrink-0 border-b border-border px-6 pb-4 pt-6 pr-14">
          <DialogTitle className="text-[17px]">{step.label}</DialogTitle>
          <DialogDescription asChild>
            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              <Badge variant={statusVariant(step.status)}>{step.status}</Badge>
              {step.agentName ? (
                <span className="font-mono text-muted-foreground">{step.agentName}</span>
              ) : null}
              {step.durationMs != null ? (
                <span className="font-mono text-muted-foreground">
                  {formatLatency(step.durationMs)}
                </span>
              ) : null}
            </div>
          </DialogDescription>
        </DialogHeader>

        {/* Native overflow, not the shared ScrollArea. Radix's viewport hard-sets
            `overflow-x: hidden` inline unless a horizontal Scrollbar is mounted,
            and wraps children in a `display: table` box that grows to its content
            — which defeats the inner `overflow-auto` on the tables and prompts.
            Its `h-full` viewport also needs a definite height, which a `flex-1`
            child of a `max-h` column does not provide. A plain block scroller has
            none of those problems. */}
        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
          <div className="space-y-2 px-6 py-4">
            {sections.length ? (
              sections.map((section, sectionIndex) => (
                <SectionShell
                  key={`${section.title}-${sectionIndex}`}
                  title={section.title}
                  meta={
                    section.kind === "table"
                      ? `${section.row_count ?? section.rows?.length ?? 0} rows`
                      : section.kind === "chunks"
                        ? `${section.total ?? section.chunks?.length ?? 0} passages`
                        : undefined
                  }
                >
                  <div className="space-y-2">
                    <SectionBody section={section} />
                    {section.kind === "code" || section.kind === "text" ? (
                      <div className="flex justify-end">
                        <CopyButton value={section.content ?? ""} />
                      </div>
                    ) : null}
                  </div>
                </SectionShell>
              ))
            ) : (
              <p className="py-10 text-center text-[13px] text-muted-foreground">
                {recorded
                  ? "This step recorded no detail."
                  : "No detail was captured for this step. Re-run the query with debug enabled."}
              </p>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-border px-6 py-3">
          <Button
            variant="secondary"
            size="sm"
            type="button"
            disabled={!hasPrev}
            onClick={() => onIndexChange(index - 1)}
          >
            <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
            Previous
          </Button>
          <span className="font-mono text-[11px] text-muted-foreground">
            Step {index + 1} of {steps.length}
          </span>
          <Button
            variant="secondary"
            size="sm"
            type="button"
            disabled={!hasNext}
            onClick={() => onIndexChange(index + 1)}
          >
            Next
            <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
