"use client";

import {
  HeartPulse,
  OctagonAlert,
  Cpu,
  CircleCheckBig,
  Timer,
  FolderArchive,
  MessagesSquare,
  TrendingUpDown,
  Network,
} from "lucide-react";

import { formatLatency } from "@/lib/format";
import { getApiBaseUrl } from "@/lib/api";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

function percentile(values: number[], p: number) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))];
}

function StatusDot({ ok }: { ok: boolean }) {
  return (
    <span className={cn("inline-block h-2 w-2 rounded-full", ok ? "bg-success pulse-dot" : "bg-destructive")} />
  );
}

function InfoRow({ icon, label, value, mono }: { icon: React.ReactNode; label: string; value: React.ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-center gap-3 px-5 py-3">
      <span className="shrink-0 text-muted-foreground">{icon}</span>
      <span className="min-w-0 flex-1 text-[12px] text-muted-foreground">{label}</span>
      <span className={cn("shrink-0 text-right text-[12px] text-foreground", mono && "max-w-[120px] truncate font-mono")}>
        {value}
      </span>
    </div>
  );
}

function StatMini({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="flex flex-col gap-0.5 px-5 py-3">
      <span className="text-[11px] text-muted-foreground">{label}</span>
      <span className="text-[20px] font-semibold leading-none tracking-tight text-foreground">{value}</span>
      {sub && <span className="text-[11px] text-muted-foreground">{sub}</span>}
    </div>
  );
}

export function ObservabilityRightPanel() {
  const queryRuns = useConsoleStore((s) => s.queryRuns);
  const documents = useConsoleStore((s) => s.documents);

  const completedRuns = queryRuns.filter((r) => r.status === "completed" && r.latencyMs != null);
  const failedCount = queryRuns.filter((r) => r.status === "failed").length;
  const latencies = completedRuns.map((r) => r.latencyMs ?? 0);
  const p50 = percentile(latencies, 50);
  const p95 = percentile(latencies, 95);
  const successRate = queryRuns.length ? Math.round((completedRuns.length / queryRuns.length) * 100) : 100;
  const avgChunks = completedRuns.length
    ? Math.round(completedRuns.reduce((s, r) => s + (r.responsePayload?.source_chunk_ids.length ?? 0), 0) / completedRuns.length)
    : 0;
  const systemOk = failedCount === 0;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto pb-4">
      {/* System info */}
      <div className="surface-panel overflow-hidden">
        <div className="border-b border-border px-5 py-4">
          <p className="text-[13px] font-semibold text-foreground">System info</p>
          <p className="mt-0.5 text-[12px] text-muted-foreground">Runtime references</p>
        </div>
        <div className="divide-y divide-border">
          <InfoRow icon={<Network className="h-3.5 w-3.5" />} label="API endpoint" value={getApiBaseUrl()} mono />
          <InfoRow
            icon={<Cpu className="h-3.5 w-3.5" />}
            label="Backend status"
            value={
              <span className="flex items-center gap-1.5">
                <StatusDot ok={systemOk} />
                {systemOk ? "Operational" : "Degraded"}
              </span>
            }
          />
          <InfoRow icon={<FolderArchive className="h-3.5 w-3.5" />} label="Tracked documents" value={String(documents.length)} />
          <InfoRow icon={<MessagesSquare className="h-3.5 w-3.5" />} label="Tracked queries" value={String(queryRuns.length)} />
          <InfoRow
            icon={<OctagonAlert className="h-3.5 w-3.5" />}
            label="Failures"
            value={<span className={failedCount > 0 ? "text-destructive" : ""}>{failedCount}</span>}
          />
        </div>
      </div>

      {/* Latency stats */}
      <div className="surface-panel overflow-hidden">
        <div className="border-b border-border px-5 py-4">
          <p className="text-[13px] font-semibold text-foreground">Latency</p>
          <p className="mt-0.5 text-[12px] text-muted-foreground">Percentile breakdown</p>
        </div>
        <div className="divide-y divide-border">
          <StatMini label="P50 (median)" value={formatLatency(p50)} />
          <StatMini label="P95" value={formatLatency(p95)} />
          <StatMini label="Success rate" value={`${successRate}%`} sub={`${completedRuns.length} of ${queryRuns.length} queries`} />
          <StatMini label="Avg. chunks" value={String(avgChunks)} sub="per completed query" />
        </div>
      </div>

      {/* Recent failures */}
      {failedCount > 0 && (
        <div className="surface-panel overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <div className="flex items-center justify-between">
              <p className="text-[13px] font-semibold text-foreground">Recent failures</p>
              <Badge variant="destructive">{failedCount}</Badge>
            </div>
          </div>
          <div className="divide-y divide-border">
            {queryRuns.filter((r) => r.status === "failed").slice(0, 5).map((run) => (
              <div key={run.id} className="px-5 py-3">
                <p className="line-clamp-1 text-[12px] font-medium text-foreground">{run.question}</p>
                <p className="mt-0.5 text-[11px] text-muted-foreground">{run.error ?? "Unknown error"}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* All clear */}
      {systemOk && queryRuns.length > 0 && (
        <div className="surface-panel p-4">
          <div className="flex items-center gap-2">
            <CircleCheckBig className="h-4 w-4 shrink-0 text-success" />
            <p className="text-[12px] font-medium text-foreground">All systems nominal</p>
          </div>
          <p className="mt-1.5 pl-6 text-[11px] text-muted-foreground">
            No failures detected in {queryRuns.length} tracked query run{queryRuns.length !== 1 ? "s" : ""}.
          </p>
        </div>
      )}
    </div>
  );
}
