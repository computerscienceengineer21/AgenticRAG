"use client";

import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { PresentationBlock, Presentation } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * Renders the structured blocks that accompany an answer.
 *
 * One switch on `block.kind`, deliberately the same shape as `SectionBody` in
 * step-detail-dialog.tsx: adding a block kind on the backend costs one case here
 * and nothing else.
 *
 * These blocks are shown *alongside* the prose answer, never instead of it. The
 * answer text is always complete on its own — if every block had been dropped by
 * backend verification, what the user reads would be unchanged.
 */

/* ── Chart tooltip ─────────────────────────────────────────────── */

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: { value: number; name: string }[];
  label?: string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2 text-[12px] shadow-md">
      <p className="mb-1 font-medium text-muted-foreground">{label}</p>
      {payload.map((p) => (
        <p key={p.name} className="text-foreground">
          <span className="text-muted-foreground">{p.name}: </span>
          {p.value}
        </p>
      ))}
    </div>
  );
}

const AXIS_PROPS = {
  stroke: "currentColor",
  className: "text-muted-foreground",
  tick: { fontSize: 11 },
  tickLine: false,
  axisLine: false,
} as const;

/* ── Chart data shaping ────────────────────────────────────────── */

/**
 * Fold the series into the row-per-x shape recharts wants.
 *
 * Points are keyed by series name so two series sharing an x value land on the
 * same row rather than producing two half-empty ones.
 */
function chartRows(block: PresentationBlock) {
  const byX = new Map<string, Record<string, string | number>>();
  for (const series of block.series ?? []) {
    for (const point of series.points ?? []) {
      const row = byX.get(point.x) ?? { x: point.x };
      row[series.name || "value"] = point.y;
      byX.set(point.x, row);
    }
  }
  return Array.from(byX.values());
}

function seriesNames(block: PresentationBlock) {
  return (block.series ?? []).map((s, i) => s.name || `series ${i + 1}`);
}

// Chart colours come from the theme so both light and dark render legibly.
const SERIES_CLASSES = [
  "var(--color-chart-1, var(--color-primary))",
  "var(--color-chart-2, var(--color-muted-foreground))",
  "var(--color-chart-3, var(--color-success, var(--color-primary)))",
  "var(--color-chart-4, var(--color-destructive))",
];

/* ── Block bodies ──────────────────────────────────────────────── */

function BlockTitle({ children }: { children?: React.ReactNode }) {
  if (!children) return null;
  return (
    <h4 className="mb-2 text-[12px] font-semibold text-foreground">{children}</h4>
  );
}

function ScrollableTable({
  columns,
  rows,
}: {
  columns: string[];
  rows: string[][];
}) {
  // The wrapper scrolls, not the page — a wide result must never push the
  // conversation sideways.
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-max min-w-full text-[12px]">
        <thead className="bg-muted/60">
          <tr>
            {columns.map((column) => (
              <th
                key={column}
                className="border-b border-border px-3 py-1.5 text-left font-medium text-muted-foreground"
              >
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowIndex} className="border-b border-border/60 last:border-0">
              {row.map((cell, cellIndex) => (
                <td key={cellIndex} className="px-3 py-1.5 text-foreground/90">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BlockBody({ block }: { block: PresentationBlock }) {
  switch (block.kind) {
    case "kpi":
      return (
        <div className="rounded-lg border border-border bg-muted/30 px-3 py-2.5">
          <p className="text-[11px] uppercase tracking-wide text-muted-foreground">
            {block.label || block.title}
          </p>
          <p className="mt-0.5 text-lg font-semibold text-foreground">{block.value}</p>
          {block.delta ? (
            <p className="text-[11px] text-muted-foreground">{block.delta}</p>
          ) : null}
        </div>
      );

    case "bar":
    case "line": {
      const rows = chartRows(block);
      const names = seriesNames(block);
      if (!rows.length || !names.length) return null;
      const Chart = block.kind === "bar" ? BarChart : LineChart;
      return (
        <div>
          <BlockTitle>{block.title}</BlockTitle>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <Chart data={rows} margin={{ left: -16, right: 8, top: 4 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  className="stroke-border"
                  vertical={false}
                />
                <XAxis dataKey="x" {...AXIS_PROPS} />
                <YAxis {...AXIS_PROPS} />
                <Tooltip content={<ChartTooltip />} />
                {names.map((name, index) =>
                  block.kind === "bar" ? (
                    <Bar
                      key={name}
                      dataKey={name}
                      fill={SERIES_CLASSES[index % SERIES_CLASSES.length]}
                      radius={[3, 3, 0, 0]}
                    />
                  ) : (
                    <Line
                      key={name}
                      type="monotone"
                      dataKey={name}
                      stroke={SERIES_CLASSES[index % SERIES_CLASSES.length]}
                      strokeWidth={2}
                      dot={false}
                    />
                  ),
                )}
              </Chart>
            </ResponsiveContainer>
          </div>
          {block.y_label ? (
            <p className="mt-1 text-[11px] text-muted-foreground">{block.y_label}</p>
          ) : null}
        </div>
      );
    }

    case "table": {
      const columns = block.columns ?? [];
      const rows = block.rows ?? [];
      if (!columns.length || !rows.length) return null;
      return (
        <div>
          <BlockTitle>{block.title}</BlockTitle>
          <ScrollableTable columns={columns} rows={rows} />
        </div>
      );
    }

    case "comparison": {
      // A comparison is a table whose first column is the thing being compared.
      // Rendered from `items` when present, otherwise from columns/rows.
      const items = block.items ?? [];
      if (items.length) {
        const attributes = Array.from(
          new Set(items.flatMap((item) => Object.keys(item.attributes ?? {}))),
        );
        if (!attributes.length) return null;
        return (
          <div>
            <BlockTitle>{block.title}</BlockTitle>
            <ScrollableTable
              columns={["", ...items.map((item) => item.label)]}
              rows={attributes.map((attribute) => [
                attribute,
                ...items.map((item) => item.attributes?.[attribute] ?? "—"),
              ])}
            />
          </div>
        );
      }
      const columns = block.columns ?? [];
      const rows = block.rows ?? [];
      if (!columns.length || !rows.length) return null;
      return (
        <div>
          <BlockTitle>{block.title}</BlockTitle>
          <ScrollableTable columns={columns} rows={rows} />
        </div>
      );
    }

    case "timeline": {
      const events = block.events ?? [];
      if (!events.length) return null;
      return (
        <div>
          <BlockTitle>{block.title}</BlockTitle>
          <ol className="space-y-2 border-l border-border pl-4">
            {events.map((event, index) => (
              <li key={index} className="relative text-[12px]">
                <span className="absolute -left-[21px] top-1.5 h-1.5 w-1.5 rounded-full bg-primary/80" />
                <span className="font-mono text-[11px] text-muted-foreground">
                  {event.date}
                </span>
                <p className="text-foreground/90">{event.label}</p>
              </li>
            ))}
          </ol>
        </div>
      );
    }

    case "callout":
      if (!block.text) return null;
      return (
        <div
          className={cn(
            "rounded-lg border px-3 py-2 text-[12px]",
            block.tone === "warning"
              ? "border-destructive/30 bg-destructive/5 text-destructive"
              : "border-border bg-muted/30 text-foreground/90",
          )}
        >
          {block.title ? <span className="font-medium">{block.title}: </span> : null}
          {block.text}
        </div>
      );

    default:
      return null;
  }
}

/* ── Entry point ───────────────────────────────────────────────── */

export function PresentationBlocks({
  presentation,
  className,
}: {
  presentation?: Presentation | null;
  className?: string;
}) {
  const blocks = presentation?.blocks ?? [];
  if (!blocks.length) return null;

  // A row of KPIs reads as one unit, so they sit side by side; everything else
  // stacks.
  const kpis = blocks.filter((block) => block.kind === "kpi");
  const rest = blocks.filter((block) => block.kind !== "kpi");

  return (
    <div className={cn("mt-3 space-y-3", className)}>
      {kpis.length ? (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {kpis.map((block, index) => (
            <BlockBody key={`kpi-${index}`} block={block} />
          ))}
        </div>
      ) : null}
      {rest.map((block, index) => (
        <BlockBody key={`${block.kind}-${index}`} block={block} />
      ))}
    </div>
  );
}
