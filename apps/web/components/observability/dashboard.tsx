"use client";

import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  HeartPulse,
  OctagonAlert,
  CircleCheckBig,
  Timer,
  TrendingUpDown,
} from "lucide-react";

import { formatLatency } from "@/lib/format";
import { useConsoleStore } from "@/stores/console-store";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

/* ── helpers ──────────────────────────────────────────────────── */

function percentile(values: number[], p: number) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))];
}

/* ── Stat card ─────────────────────────────────────────────────── */

type StatCardProps = {
  label: string;
  value: string;
  sub?: string;
  icon: React.ReactNode;
  trend?: "up" | "down" | "neutral";
  accent?: boolean;
};

function StatCard({ label, value, sub, icon, trend, accent }: StatCardProps) {
  return (
    <div
      className={cn(
        "surface-panel flex flex-col gap-4 p-5",
        accent && "border-primary/20 bg-primary/5",
      )}
    >
      <div className="flex items-center justify-between">
        <span className="text-[12px] font-medium text-muted-foreground">{label}</span>
        <span
          className={cn(
            "flex h-7 w-7 items-center justify-center rounded-lg border",
            accent
              ? "border-primary/20 bg-primary/10 text-primary"
              : "border-border bg-muted text-muted-foreground",
          )}
        >
          {icon}
        </span>
      </div>
      <div>
        <p className="text-[28px] font-semibold leading-none tracking-tight text-foreground">
          {value}
        </p>
        {sub && (
          <p className="mt-1.5 text-[12px] text-muted-foreground">{sub}</p>
        )}
      </div>
    </div>
  );
}

/* ── Chart tooltip ─────────────────────────────────────────────── */

function ChartTooltip({
  active,
  payload,
  label,
  formatter,
}: {
  active?: boolean;
  payload?: { value: number; name: string }[];
  label?: string;
  formatter?: (v: number) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2 shadow-md text-[12px]">
      <p className="font-medium text-muted-foreground mb-1">{label}</p>
      {payload.map((p) => (
        <p key={p.name} className="text-foreground">
          {formatter ? formatter(p.value) : p.value}
        </p>
      ))}
    </div>
  );
}

/* ── Main ──────────────────────────────────────────────────────── */

export function ObservabilityDashboard() {
  const queryRuns = useConsoleStore((s) => s.queryRuns);
  const documents = useConsoleStore((s) => s.documents);

  const completedRuns = queryRuns.filter(
    (r) => r.status === "completed" && r.latencyMs != null,
  );
  const failedCount = queryRuns.filter((r) => r.status === "failed").length;
  const latencies = completedRuns.map((r) => r.latencyMs ?? 0);
  const p50 = percentile(latencies, 50);
  const p95 = percentile(latencies, 95);
  const avgChunks =
    completedRuns.length
      ? Math.round(
          completedRuns.reduce(
            (s, r) => s + (r.responsePayload?.source_chunk_ids.length ?? 0),
            0,
          ) / completedRuns.length,
        )
      : 0;

  const systemOk = failedCount === 0;

  // Chart data — oldest first
  const chartData = [...completedRuns].reverse().slice(-12).map((r, i) => ({
    name: `Q${i + 1}`,
    latency: r.latencyMs ?? 0,
    chunks: r.responsePayload?.source_chunk_ids.length ?? 0,
  }));

  const successRate =
    queryRuns.length
      ? Math.round((completedRuns.length / queryRuns.length) * 100)
      : 100;

  /* axis / grid colours adapt to theme via CSS vars */
  const axisColor = "var(--muted-foreground)";
  const gridColor = "var(--border)";

  return (
    <div className="space-y-5">
      {/* ── Stat row ── */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="System health"
          value={systemOk ? "Nominal" : "Degraded"}
          sub={systemOk ? "All systems operational" : `${failedCount} recent failures`}
          icon={<HeartPulse className="h-3.5 w-3.5" />}
          accent={!systemOk}
        />
        <StatCard
          label="P50 latency"
          value={formatLatency(p50)}
          sub={`P95 ${formatLatency(p95)}`}
          icon={<Timer className="h-3.5 w-3.5" />}
        />
        <StatCard
          label="Success rate"
          value={`${successRate}%`}
          sub={`${completedRuns.length} of ${queryRuns.length} completed`}
          icon={<CircleCheckBig className="h-3.5 w-3.5" />}
        />
        <StatCard
          label="Avg. retrieved chunks"
          value={String(avgChunks)}
          sub={`${documents.filter((d) => d.status === "indexed").length} indexed documents`}
          icon={<TrendingUpDown className="h-3.5 w-3.5" />}
        />
      </div>

      {/* ── Charts row ── */}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        {/* Latency area chart */}
        <div className="surface-panel p-5">
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <p className="text-[13px] font-semibold text-foreground">Query latency</p>
              <p className="mt-0.5 text-[12px] text-muted-foreground">
                Execution time per completed query (ms)
              </p>
            </div>
            <Badge variant="muted">{chartData.length} runs</Badge>
          </div>
          {chartData.length ? (
            <div className="h-[200px]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ left: -16, right: 4 }}>
                  <defs>
                    <linearGradient id="latencyGrad" x1="0" x2="0" y1="0" y2="1">
                      <stop offset="0%" stopColor="var(--primary)" stopOpacity={0.25} />
                      <stop offset="100%" stopColor="var(--primary)" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={gridColor} strokeOpacity={0.4} vertical={false} />
                  <XAxis
                    dataKey="name"
                    stroke={axisColor}
                    strokeOpacity={0.6}
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 11 }}
                  />
                  <YAxis
                    stroke={axisColor}
                    strokeOpacity={0.6}
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 11 }}
                    tickFormatter={(v: number) => `${v}ms`}
                  />
                  <Tooltip content={<ChartTooltip formatter={(v) => `${v} ms`} />} />
                  <Area
                    type="monotone"
                    dataKey="latency"
                    stroke="var(--primary)"
                    strokeWidth={2}
                    fill="url(#latencyGrad)"
                    dot={false}
                    activeDot={{ r: 4, fill: "var(--primary)" }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyChart label="No query data yet" />
          )}
        </div>

        {/* Chunks bar chart */}
        <div className="surface-panel p-5">
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <p className="text-[13px] font-semibold text-foreground">Retrieved chunks</p>
              <p className="mt-0.5 text-[12px] text-muted-foreground">
                Evidence chunks per query
              </p>
            </div>
            <Badge variant="muted">Last {chartData.length}</Badge>
          </div>
          {chartData.length ? (
            <div className="h-[200px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ left: -16, right: 4 }}>
                  <CartesianGrid stroke={gridColor} strokeOpacity={0.4} vertical={false} />
                  <XAxis
                    dataKey="name"
                    stroke={axisColor}
                    strokeOpacity={0.6}
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 11 }}
                  />
                  <YAxis
                    stroke={axisColor}
                    strokeOpacity={0.6}
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip content={<ChartTooltip formatter={(v) => `${v} chunks`} />} />
                  <Bar
                    dataKey="chunks"
                    fill="var(--primary)"
                    fillOpacity={0.85}
                    radius={[4, 4, 0, 0]}
                    maxBarSize={32}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyChart label="No query data yet" />
          )}
        </div>
      </div>

      {/* ── Trace log ── */}
      <div>
        <div className="surface-panel overflow-hidden">
          <div className="border-b border-border px-5 py-4">
            <div className="flex items-center justify-between">
              <p className="text-[13px] font-semibold text-foreground">Query traces</p>
              <Badge variant="muted">{queryRuns.length} total</Badge>
            </div>
            <p className="mt-0.5 text-[12px] text-muted-foreground">
              Recent queries with status and timing
            </p>
          </div>
          <div className="divide-y divide-border">
            {queryRuns.length ? (
              queryRuns.slice(0, 8).map((run) => (
                <div key={run.id} className="flex items-start gap-3 px-5 py-3 hover:bg-muted/30">
                  <div className="mt-0.5">
                    {run.status === "completed" ? (
                      <CircleCheckBig className="h-3.5 w-3.5 text-success" />
                    ) : run.status === "failed" ? (
                      <OctagonAlert className="h-3.5 w-3.5 text-destructive" />
                    ) : (
                      <Timer className="h-3.5 w-3.5 animate-pulse text-warning" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="line-clamp-1 text-[13px] font-medium text-foreground">
                      {run.question}
                    </p>
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
                      <span>{run.responsePayload?.source_chunk_ids.length ?? 0} chunks</span>
                      {run.latencyMs != null && (
                        <span>{formatLatency(run.latencyMs)}</span>
                      )}
                    </div>
                  </div>
                  <Badge
                    variant={
                      run.status === "completed"
                        ? "success"
                        : run.status === "failed"
                          ? "destructive"
                          : "warning"
                    }
                    className="shrink-0"
                  >
                    {run.status}
                  </Badge>
                </div>
              ))
            ) : (
              <div className="flex min-h-[200px] flex-col items-center justify-center px-6 text-center">
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-muted">
                  <HeartPulse className="h-4 w-4 text-muted-foreground" />
                </div>
                <p className="mt-3 text-[13px] font-medium text-foreground">No traces yet</p>
                <p className="mt-1 max-w-[200px] text-[12px] text-muted-foreground">
                  Run a query in the Playground to populate traces.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ── Helpers ───────────────────────────────────────────────────── */

function EmptyChart({ label }: { label: string }) {
  return (
    <div className="flex h-[200px] items-center justify-center rounded-lg border border-dashed border-border">
      <p className="text-[12px] text-muted-foreground">{label}</p>
    </div>
  );
}

