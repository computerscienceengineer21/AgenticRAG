"use client";

import { CircleCheckBig, CircleDashed, CircleX, LoaderCircle } from "lucide-react";

import { formatLatency } from "@/lib/format";
import type { PipelineStep } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

type ExecutionStepsProps = {
  steps: PipelineStep[];
  compact?: boolean;
  className?: string;
  /** Opens the step's detail view. Rows stay inert when omitted. */
  onSelectStep?: (index: number) => void;
  selectedIndex?: number;
};

function StepIcon({ status }: { status: PipelineStep["status"] }) {
  if (status === "active") {
    return (
      <LoaderCircle className="h-4 w-4 animate-spin text-primary" />
    );
  }
  if (status === "done") {
    return <CircleCheckBig className="h-4 w-4 text-success" />;
  }
  if (status === "failed") {
    return <CircleX className="h-4 w-4 text-destructive" />;
  }
  return <CircleDashed className="h-4 w-4 text-muted-foreground/40" />;
}

function statusVariant(
  status: PipelineStep["status"],
): "success" | "destructive" | "warning" | "muted" {
  if (status === "done") return "success";
  if (status === "failed") return "destructive";
  if (status === "active") return "warning";
  return "muted";
}

function iconBg(status: PipelineStep["status"]) {
  if (status === "done") return "bg-success/10 border-success/25";
  if (status === "failed") return "bg-destructive/10 border-destructive/25";
  if (status === "active") return "bg-primary/10 border-primary/25";
  return "bg-muted border-border";
}

export function ExecutionSteps({
  steps,
  compact = false,
  className,
  onSelectStep,
  selectedIndex,
}: ExecutionStepsProps) {
  const Content = onSelectStep ? "button" : "div";

  return (
    <div className={cn("space-y-0", className)}>
      {steps.map((step, index) => {
        const isLast = index === steps.length - 1;
        // Deep research sub-question hops nest under the step that spawned them.
        const isNested = step.depth != null;
        return (
          <div
            key={step.id}
            className={cn("relative flex gap-3", isNested && "pl-5")}
          >
            {/* Timeline track */}
            <div className="flex flex-col items-center">
              <div
                className={cn(
                  "flex h-8 w-8 shrink-0 items-center justify-center rounded-full border",
                  iconBg(step.status),
                  compact && "h-7 w-7",
                )}
              >
                <StepIcon status={step.status} />
              </div>
              {!isLast && (
                <div
                  className={cn(
                    "w-px flex-1 my-1",
                    step.status === "done"
                      ? "bg-success/30"
                      : step.status === "active"
                        ? "bg-primary/30"
                        : "bg-border",
                  )}
                  style={{ minHeight: "16px" }}
                />
              )}
            </div>

            {/* Content — a button when the caller wants the detail view, so the
                row is reachable by Tab and opens with Enter or Space. */}
            <Content
              {...(onSelectStep
                ? {
                    type: "button" as const,
                    onClick: () => onSelectStep(index),
                    "aria-haspopup": "dialog" as const,
                  }
                : {})}
              className={cn(
                "min-w-0 flex-1 rounded-lg border text-left",
                compact ? "mb-2 px-3 py-2" : "mb-3 px-4 py-3",
                step.status === "active"
                  ? "border-primary/20 bg-primary/5"
                  : step.status === "done"
                    ? "border-success/15 bg-success/5"
                    : step.status === "failed"
                      ? "border-destructive/20 bg-destructive/5"
                      : "border-border bg-muted/30",
                onSelectStep &&
                  "cursor-pointer transition-colors hover:border-primary/30 hover:bg-primary/5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary",
                selectedIndex === index && "border-primary/40 bg-primary/10",
              )}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <p
                    className={cn(
                      "font-medium text-foreground",
                      compact ? "text-[12px]" : "text-[13px]",
                    )}
                  >
                    {step.label}
                  </p>
                  {step.detail && (
                    <p
                      className={cn(
                        "mt-0.5 line-clamp-2 text-muted-foreground",
                        compact ? "text-[11px]" : "text-[12px] leading-5",
                      )}
                    >
                      {step.detail}
                    </p>
                  )}
                </div>
                <div className="shrink-0 text-right">
                  <Badge variant={statusVariant(step.status)}>
                    {step.status}
                  </Badge>
                  {step.durationMs != null && (
                    <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                      {formatLatency(step.durationMs)}
                    </p>
                  )}
                </div>
              </div>
            </Content>
          </div>
        );
      })}
    </div>
  );
}
