"use client";

import { useEffect, useMemo, useState } from "react";
import { ScanText, Sparkles, Wand2 } from "lucide-react";

import { ExecutionSteps } from "@/components/playground/execution-steps";
import { StepDetailDialog } from "@/components/playground/step-detail-dialog";
import { formatLatency } from "@/lib/format";
import { selectRetrievalChunks } from "@/lib/execution-debug";
import { buildStepTimingEntries } from "@/lib/pipeline-steps";
import type {
  Citation,
  DeepResearchDebug,
  ExecutionDebug,
  ExecutionDebugChunk,
} from "@/lib/types";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

type RetrievalPreview = {
  id: string;
  name: string;
  excerpt: string;
  documentId: string;
  pageStart?: number | null;
  rank: number;
};

function buildChunkLabel(
  rank: number,
  content: string,
  maxPreview = 72,
): string {
  const preview = content.replace(/\s+/g, " ").trim();
  const truncated =
    preview.length > maxPreview
      ? `${preview.slice(0, maxPreview).trim()}…`
      : preview;
  return `chunk${rank}.${truncated || "No preview available"}`;
}

function mapDebugChunks(
  chunks: ExecutionDebugChunk[] | undefined,
): RetrievalPreview[] {
  if (!chunks?.length) return [];
  return chunks.map((chunk, index) => {
    const rank = index + 1;
    const content = chunk.content ?? "";
    return {
      id: chunk.id,
      name: buildChunkLabel(rank, content),
      excerpt: content || "No excerpt returned for this chunk.",
      documentId: chunk.document_id ?? "unknown",
      pageStart: chunk.page_start,
      rank,
    };
  });
}

const DEBUG_FALLBACK =
  "Not returned — ensure include_debug: true in Params and restart the API.";

type RuntimeField = { label: string; value: string; multiline?: boolean };

function formatEnumLabel(value?: string | null): string | undefined {
  if (!value) return undefined;
  const normalized = value
    .replace(/^RetrievalIntent\./, "")
    .replace(/^RetrievalStrategy\./, "")
    .replace(/^AnswerType\./, "")
    .toLowerCase();
  return normalized === "unknown" ? "unknown (not classified)" : normalized;
}

function buildRuntimeFields(
  debug: ExecutionDebug | null | undefined,
): RuntimeField[] {
  const retrievalStrategy = formatEnumLabel(debug?.retrieval_strategy);
  const transformSkipped = debug?.query_transform_skipped === true;
  const transformTools = transformSkipped
    ? "Skipped (clear simple query)"
    : debug?.applied_tools?.length
      ? debug.applied_tools.join(", ")
      : undefined;
  const transformTrace = transformSkipped
    ? debug?.query_transform_skip_reason ?? "Query sent directly to retrieval."
    : debug?.transformation_trace?.length
      ? debug.transformation_trace
          .map((e) => `${e.tool || "tool"}${e.description ? ` — ${e.description}` : ""}`)
          .join("\n")
      : undefined;

  return [
    { label: "Transform tools", value: transformTools ?? (debug ? "—" : DEBUG_FALLBACK) },
    { label: "Transform trace", value: transformTrace ?? (debug ? "—" : DEBUG_FALLBACK), multiline: true },
    { label: "Retrieval strategy", value: retrievalStrategy ?? (debug ? "—" : DEBUG_FALLBACK) },
    { label: "Retrieval backend", value: debug?.retrieval_backend ?? (debug ? "—" : DEBUG_FALLBACK) },
    { label: "Generation model", value: debug?.generation_model ?? (debug ? "—" : DEBUG_FALLBACK) },
    { label: "Generation strategy", value: debug?.generation_strategy ?? (debug ? "—" : DEBUG_FALLBACK) },
    { label: "Generation provider", value: debug?.generation_provider ?? (debug ? "—" : DEBUG_FALLBACK) },
  ];
}

function buildTransformedQueryFields(
  debug: ExecutionDebug | null | undefined,
  fallbackQuestion?: string,
): RuntimeField[] {
  const original =
    debug?.original_query?.trim() ||
    fallbackQuestion?.trim() ||
    undefined;
  const transformSkipped = debug?.query_transform_skipped === true;
  const transformed = transformSkipped
    ? "Skipped — original query used for retrieval"
    : debug?.transformed_query?.trim() || undefined;
  const rewritten = debug?.rewritten_queries?.length
    ? debug.rewritten_queries.join("\n")
    : undefined;
  const keyword = debug?.keyword_queries?.length
    ? debug.keyword_queries.join("\n")
    : undefined;
  const semantic = debug?.semantic_queries?.length
    ? debug.semantic_queries.join("\n")
    : undefined;

  return [
    {
      label: "Original query",
      value: original ?? (debug ? "—" : DEBUG_FALLBACK),
      multiline: true,
    },
    {
      label: "Transformed query",
      value: transformed ?? (debug ? "—" : DEBUG_FALLBACK),
      multiline: true,
    },
    {
      label: "Rewritten queries",
      value: rewritten ?? (debug ? "—" : DEBUG_FALLBACK),
      multiline: true,
    },
    {
      label: "Keyword queries",
      value: keyword ?? (debug ? "—" : DEBUG_FALLBACK),
      multiline: true,
    },
    {
      label: "Semantic queries",
      value: semantic ?? (debug ? "—" : DEBUG_FALLBACK),
      multiline: true,
    },
  ];
}

function mapCitations(citations: Citation[] | undefined): RetrievalPreview[] {
  if (!citations?.length) return [];
  return citations.map((citation, index) => {
    const rank = index + 1;
    const content = citation.excerpt ?? "";
    return {
      id: citation.chunk_id,
      name: buildChunkLabel(rank, content),
      excerpt: content || "No excerpt returned for this chunk.",
      documentId: citation.document_id,
      pageStart: citation.page_start,
      rank,
    };
  });
}

function EmptyState({ label, detail }: { label: string; detail: string }) {
  return (
    <div className="flex min-h-[240px] flex-col items-center justify-center rounded-xl border border-dashed border-border bg-muted/20 px-6 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-full bg-muted">
        <Wand2 className="h-4 w-4 text-muted-foreground" />
      </div>
      <p className="mt-3 text-[13px] font-medium text-foreground">{label}</p>
      <p className="mt-1 max-w-[260px] text-[12px] leading-5 text-muted-foreground">
        {detail}
      </p>
    </div>
  );
}

function DebugFieldCard({ field }: { field: RuntimeField }) {
  return (
    <div className="rounded-lg border border-border bg-muted/30 px-4 py-3">
      <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
        {field.label}
      </p>
      <p
        className={`mt-1.5 text-[13px] leading-6 text-foreground ${
          field.multiline ? "whitespace-pre-wrap font-mono text-[12px]" : ""
        }`}
      >
        {field.value}
      </p>
    </div>
  );
}

const DEEP_TRIGGER_LABELS: Record<string, string> = {
  missing_information: "The sources did not cover the question",
  low_confidence: "The first answer was low confidence",
  no_sources_cited: "No sources backed the first answer",
  forced_by_user: "Requested for this query (Always mode)",
  deep_only_requested: "Ran directly, single pass skipped (Deep only mode)",
};

const DEEP_STOP_LABELS: Record<string, string> = {
  evidence_sufficient: "Found enough evidence",
  planner_reported_sufficient: "Planner had enough to answer",
  no_new_evidence: "Further hops found nothing new",
  hop_budget_exhausted: "Hit the retrieval hop budget",
  max_depth_reached: "Hit the maximum depth",
  time_budget_exhausted: "Hit the time budget",
  planner_proposed_no_sub_questions: "Planner had nothing left to ask",
  planner_repeated_sub_questions: "Planner only repeated earlier questions",
};

function humanize(value: string, labels: Record<string, string>): string {
  return labels[value] ?? value.replace(/_/g, " ");
}

/**
 * Explains a deep research escalation: why it fired, how far it went, the
 * sub-questions it asked, and the working behind any derived value.
 */
function DeepResearchPanel({ deep }: { deep: DeepResearchDebug }) {
  const hops = deep.sub_questions ?? [];

  return (
    <div className="mb-3 rounded-lg border border-primary/20 bg-primary/5 px-4 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <Sparkles className="h-3.5 w-3.5 shrink-0 text-primary" />
        <p className="text-[13px] font-semibold text-foreground">Deep research</p>
        <Badge variant="secondary">
          depth {deep.depth_reached ?? 0} · {deep.hops_used ?? 0} hops
        </Badge>
        {deep.duration_ms != null ? (
          <span className="font-mono text-[11px] text-muted-foreground">
            {formatLatency(deep.duration_ms)}
          </span>
        ) : null}
      </div>

      <dl className="mt-2.5 grid gap-1.5 text-[12px] leading-5">
        {deep.trigger_reason ? (
          <div className="flex gap-2">
            <dt className="shrink-0 text-muted-foreground">Engaged because</dt>
            <dd className="text-foreground">
              {humanize(deep.trigger_reason, DEEP_TRIGGER_LABELS)}
            </dd>
          </div>
        ) : null}
        {deep.stopped_because ? (
          <div className="flex gap-2">
            <dt className="shrink-0 text-muted-foreground">Stopped because</dt>
            <dd className="text-foreground">
              {humanize(deep.stopped_because, DEEP_STOP_LABELS)}
            </dd>
          </div>
        ) : null}
        {deep.evidence_chunks != null ? (
          <div className="flex gap-2">
            <dt className="shrink-0 text-muted-foreground">Evidence gathered</dt>
            <dd className="text-foreground">{deep.evidence_chunks} passages</dd>
          </div>
        ) : null}
      </dl>

      {deep.derivation ? (
        <div className="mt-3 rounded-md border border-border bg-background/60 px-3 py-2">
          <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
            Derivation
          </p>
          <p className="mt-1.5 whitespace-pre-wrap break-words font-mono text-[12px] leading-6 text-foreground">
            {deep.derivation}
          </p>
        </div>
      ) : null}

      {hops.length ? (
        <details className="group mt-3">
          <summary className="cursor-pointer list-none text-[12px] font-medium text-primary">
            {hops.length} sub-question{hops.length === 1 ? "" : "s"} asked
            <span className="ml-1 text-muted-foreground group-open:hidden">— show</span>
            <span className="ml-1 hidden text-muted-foreground group-open:inline">
              — hide
            </span>
          </summary>
          <ol className="mt-2 space-y-2">
            {hops.map((hop, index) => (
              <li
                key={`${hop.question}-${index}`}
                className="rounded-md border border-border bg-background/60 px-3 py-2"
              >
                <div className="flex items-start gap-2">
                  <Badge variant="muted">H{hop.depth ?? "?"}</Badge>
                  <p className="min-w-0 flex-1 text-[12px] leading-5 text-foreground">
                    {hop.question}
                  </p>
                </div>
                {hop.reason ? (
                  <p className="mt-1 text-[11px] leading-5 text-muted-foreground">
                    {hop.reason}
                  </p>
                ) : null}
                <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                  {hop.error
                    ? `failed: ${hop.error}`
                    : `${hop.new_chunks ?? 0} new of ${hop.chunks_found ?? 0} found`}
                  {hop.duration_ms != null ? ` · ${formatLatency(hop.duration_ms)}` : ""}
                </p>
              </li>
            ))}
          </ol>
        </details>
      ) : null}

      {deep.remaining_gaps?.length ? (
        <div className="mt-3">
          <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
            Still missing
          </p>
          <ul className="mt-1.5 list-disc space-y-1 pl-4 text-[12px] leading-5 text-foreground">
            {deep.remaining_gaps.map((gap, index) => (
              <li key={`${gap}-${index}`}>{gap}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

export function PipelineView() {
  const queryRuns = useConsoleStore((s) => s.queryRuns);
  const selectedQueryRunId = useConsoleStore((s) => s.selectedQueryRunId);
  const selectedRun =
    queryRuns.find((run) => run.id === selectedQueryRunId) ?? queryRuns[0];
  const response = selectedRun?.responsePayload;
  const debug = response?.execution_debug;

  const steps = useMemo(() => selectedRun?.steps ?? [], [selectedRun]);

  const [openStepIndex, setOpenStepIndex] = useState<number | null>(null);

  // Switching runs would otherwise leave the dialog pointed at an index that
  // belongs to a different timeline.
  useEffect(() => {
    setOpenStepIndex(null);
  }, [selectedQueryRunId]);

  const { chunks: retrievalChunkSource, rerankingRan } = useMemo(
    () => selectRetrievalChunks(debug, steps),
    [debug, steps],
  );

  const retrievalPreviews = useMemo(() => {
    const fromDebug = mapDebugChunks(retrievalChunkSource);
    if (fromDebug.length) return fromDebug;
    return mapCitations(response?.citations);
  }, [retrievalChunkSource, response?.citations]);

  const runtimeFields = useMemo(() => buildRuntimeFields(debug), [debug]);
  const transformedQueryFields = useMemo(
    () => buildTransformedQueryFields(debug, selectedRun?.question),
    [debug, selectedRun?.question],
  );
  const stepTimingEntries = useMemo(() => buildStepTimingEntries(debug), [debug]);
  const deepResearch = debug?.deep_research?.engaged ? debug.deep_research : null;

  return (
    <div className="surface-panel flex h-full min-h-0 min-w-0 flex-col">
      {/* Header */}
      <div className="border-b border-border px-5 py-4">
        <p className="text-[14px] font-semibold text-foreground">
          Execution Inspector
        </p>
        <p className="mt-0.5 text-[12px] text-muted-foreground">
          Timeline, runtime metadata, retrieval evidence, and transformed query.
          Select a step to inspect its inputs and outputs.
        </p>
      </div>

      <div className="min-h-0 flex-1 p-4">
        <Tabs
          defaultValue="timeline"
          className="flex h-full min-h-0 flex-col gap-4"
        >
          <TabsList className="shrink-0 w-full">
            <TabsTrigger value="timeline" className="flex-1">Timeline</TabsTrigger>
            <TabsTrigger value="runtime" className="flex-1">Runtime</TabsTrigger>
            <TabsTrigger value="retrieval" className="flex-1">Retrieval</TabsTrigger>
            <TabsTrigger value="transformed" className="flex-1">Transformed Query</TabsTrigger>
          </TabsList>

          {/* Timeline */}
          <TabsContent value="timeline" className="min-h-0 flex-1">
            <ScrollArea className="h-full max-h-[560px]">
              <div className="pr-2">
                {deepResearch ? <DeepResearchPanel deep={deepResearch} /> : null}
                {steps.length ? (
                  <ExecutionSteps
                    steps={steps}
                    onSelectStep={setOpenStepIndex}
                    selectedIndex={openStepIndex ?? undefined}
                  />
                ) : (
                  <EmptyState
                    label="No traces available"
                    detail="Run a query to populate the execution timeline."
                  />
                )}
              </div>
            </ScrollArea>
          </TabsContent>

          {/* Runtime */}
          <TabsContent value="runtime" className="min-h-0 flex-1">
            <ScrollArea className="h-full max-h-[560px]">
              <div className="space-y-2 pr-2">
                {!debug ? (
                  <EmptyState
                    label="No runtime metadata"
                    detail={DEBUG_FALLBACK}
                  />
                ) : (
                  <>
                    {/* Step timing */}
                    <div className="rounded-lg border border-border bg-muted/30 px-4 py-3">
                      <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                        Step timing
                      </p>
                      {stepTimingEntries.length ? (
                        <div className="mt-2.5 space-y-2">
                          {stepTimingEntries.map((entry, i) => (
                            <div
                              key={`${entry.agentName}-${i}`}
                              className="flex items-center justify-between gap-3"
                            >
                              <span className="text-[13px] text-foreground">
                                {entry.label}
                              </span>
                              <span className="font-mono text-[12px] text-muted-foreground">
                                {entry.durationMs != null
                                  ? formatLatency(entry.durationMs)
                                  : "—"}
                              </span>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="mt-2 text-[13px] text-muted-foreground">—</p>
                      )}
                    </div>

                    {runtimeFields.map((field) => (
                      <DebugFieldCard key={field.label} field={field} />
                    ))}
                  </>
                )}
              </div>
            </ScrollArea>
          </TabsContent>

          {/* Retrieval */}
          <TabsContent value="retrieval" className="min-h-0 flex-1">
            <ScrollArea className="h-full max-h-[560px]">
              <div className="space-y-2 pr-2">
                {rerankingRan ? (
                  <div className="flex items-center gap-2 px-1 pb-1">
                    <Badge variant="secondary">Showing reranked results</Badge>
                  </div>
                ) : null}
                {retrievalPreviews.length ? (
                  retrievalPreviews.map((preview) => (
                    <details
                      key={preview.id}
                      className="group rounded-lg border border-border bg-muted/20 open:border-primary/20 open:bg-primary/5"
                    >
                      <summary className="flex cursor-pointer list-none items-center gap-3 px-4 py-3">
                        <ScanText className="h-3.5 w-3.5 shrink-0 text-primary" />
                        <div className="min-w-0 flex-1">
                          <p className="truncate font-mono text-[13px] font-medium text-foreground">
                            {preview.name}
                          </p>
                          <div className="mt-0.5 flex gap-3 text-[11px] text-muted-foreground">
                            <span>Page {preview.pageStart ?? "N/A"}</span>
                            <span>Rank {preview.rank}</span>
                          </div>
                        </div>
                        <Badge variant="muted">{preview.id.slice(0, 8)}</Badge>
                      </summary>
                      <div className="border-t border-border px-4 pb-4 pt-3">
                        <p className="font-mono text-[11px] text-muted-foreground mb-2">
                          Full content
                        </p>
                        <p className="whitespace-pre-wrap break-words font-sans text-[13px] leading-6 text-foreground">
                          {preview.excerpt}
                        </p>
                        <div className="mt-3 grid gap-2 text-[11px] text-muted-foreground sm:grid-cols-2">
                          <div className="rounded-md border border-border bg-muted/30 px-3 py-2">
                            Document:{" "}
                            <span className="font-mono">{preview.documentId}</span>
                          </div>
                          <div className="rounded-md border border-border bg-muted/30 px-3 py-2">
                            Chunk:{" "}
                            <span className="font-mono">{preview.id}</span>
                          </div>
                        </div>
                      </div>
                    </details>
                  ))
                ) : (
                  <EmptyState
                    label="No retrieval data"
                    detail="Retrieved chunks will appear here after a successful query."
                  />
                )}
              </div>
            </ScrollArea>
          </TabsContent>

          {/* Transformed Query */}
          <TabsContent value="transformed" className="min-h-0 flex-1">
            <ScrollArea className="h-full max-h-[560px]">
              <div className="space-y-2 pr-2">
                {!debug ? (
                  <EmptyState
                    label="No transformed query data"
                    detail={DEBUG_FALLBACK}
                  />
                ) : (
                  transformedQueryFields.map((field) => (
                    <DebugFieldCard key={field.label} field={field} />
                  ))
                )}
              </div>
            </ScrollArea>
          </TabsContent>
        </Tabs>
      </div>

      {openStepIndex != null ? (
        <StepDetailDialog
          steps={steps}
          index={openStepIndex}
          debug={debug}
          onIndexChange={setOpenStepIndex}
          onClose={() => setOpenStepIndex(null)}
        />
      ) : null}
    </div>
  );
}
