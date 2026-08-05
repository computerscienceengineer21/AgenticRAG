"use client";

import React, { useState } from "react";
import { Check, Copy } from "lucide-react";

type ListItem = {
  text: string;
  indent: number;
  type: "bullet" | "ordered";
};

// Currency and math symbols that must render verbatim, never reinterpreted as
// markdown structure (e.g. "- ₹500" should stay text, not become a bullet).
const SYMBOL_LEADING_RE = /^[$₹€£¥₩₽σδεΣΔΩΦΨ∑∏∫√∞±×÷≈≠≤≥]/;

function renderInline(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  let index = 0;

  // Regex to match:
  // 1. Bold: **text** or __text__
  // 2. Inline code: `code`
  // 3. Links: [text](url)
  const regex = /(\*\*|__)(.*?)\1|(`)(.*?)\3|\[([^\]]+)\]\(([^)]+)\)/g;
  let match;

  while ((match = regex.exec(text)) !== null) {
    const beforeText = text.substring(index, match.index);
    if (beforeText) {
      parts.push(beforeText);
    }

    if (match[1]) {
      // Bold
      parts.push(
        <strong key={match.index} className="font-semibold text-foreground">
          {match[2]}
        </strong>
      );
    } else if (match[3]) {
      // Inline code
      parts.push(
        <code
          key={match.index}
          className="px-1.5 py-0.5 rounded bg-muted font-mono text-[11px] border border-border text-foreground font-medium"
        >
          {match[4]}
        </code>
      );
    } else if (match[5]) {
      // Link
      parts.push(
        <a
          key={match.index}
          href={match[6]}
          target="_blank"
          rel="noopener noreferrer"
          className="text-primary hover:underline font-medium inline-flex items-center gap-0.5"
        >
          {match[5]}
        </a>
      );
    }

    index = regex.lastIndex;
  }

  const afterText = text.substring(index);
  if (afterText) {
    parts.push(afterText);
  }

  return parts.length > 0 ? parts : [text];
}

function CodeBlock({ code, lang }: { code: string; lang?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      // Ignore copy errors
    }
  };

  return (
    <div className="group relative my-3.5 overflow-hidden rounded-xl border border-border bg-muted/30">
      <div className="flex items-center justify-between border-b border-border bg-muted/60 px-4 py-1.5 text-[11px] text-muted-foreground font-mono">
        <span>{lang || "code"}</span>
        <button
          onClick={handleCopy}
          className="flex items-center gap-1 rounded px-1.5 py-0.5 hover:bg-border/60 transition-colors cursor-pointer"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-success" />
              <span className="text-success text-[10px]">Copied!</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              <span className="text-[10px]">Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto p-4 text-[12px] leading-relaxed font-mono text-foreground">
        <code>{code}</code>
      </pre>
    </div>
  );
}

/**
 * A pipe-delimited row split into cells.
 *
 * Leading and trailing pipes are optional, so both `| a | b |` and `a | b` work.
 */
function splitRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());
}

/** Whether a line is the `|---|---|` separator that makes a table a table. */
function isTableDivider(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|") || !trimmed.includes("-")) return false;
  return splitRow(trimmed).every((cell) => /^:?-{1,}:?$/.test(cell));
}

function MarkdownTable({ header, rows }: { header: string[]; rows: string[][] }) {
  // The wrapper scrolls rather than the page, so a wide table cannot push the
  // conversation sideways.
  return (
    <div className="my-3 overflow-x-auto rounded-lg border border-border">
      <table className="w-max min-w-full text-[12px]">
        <thead className="bg-muted/60">
          <tr>
            {header.map((cell, index) => (
              <th
                key={index}
                className="border-b border-border px-3 py-1.5 text-left font-medium text-muted-foreground"
              >
                {renderInline(cell)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowIndex} className="border-b border-border/60 last:border-0">
              {row.map((cell, cellIndex) => (
                <td key={cellIndex} className="px-3 py-1.5 text-foreground/90">
                  {renderInline(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MarkdownList({ items }: { items: ListItem[] }) {
  return (
    <ul className="my-2.5 space-y-1.5 list-none pl-1">
      {items.map((item, index) => {
        // Compute left padding based on line indentation
        const paddingLeft = item.indent > 0 ? `${item.indent * 8}px` : "0px";
        return (
          <li
            key={index}
            className="flex items-start text-[13px] leading-6 text-foreground/90"
            style={{ paddingLeft }}
          >
            {item.type === "bullet" ? (
              item.indent > 0 ? (
                // Indented bullet is rendered as an empty circle
                <span className="mr-2.5 mt-2 h-1.5 w-1.5 shrink-0 rounded-full border border-primary/80 bg-transparent" />
              ) : (
                // Base bullet is rendered as a solid primary color dot
                <span className="mr-2.5 mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-primary/80" />
              )
            ) : (
              <span className="mr-2 font-mono text-[11px] font-semibold text-muted-foreground select-none min-w-[14px] text-right mt-0.5">
                {index + 1}.
              </span>
            )}
            <span className="flex-1">{renderInline(item.text)}</span>
          </li>
        );
      })}
    </ul>
  );
}

export function Markdown({ content }: { content: string }) {
  if (!content) return null;

  const lines = content.split("\n");
  const elements: React.ReactNode[] = [];

  let inCodeBlock = false;
  let codeBlockLines: string[] = [];
  let codeBlockLang = "";

  let currentListItems: ListItem[] = [];

  const flushList = () => {
    if (currentListItems.length === 0) return;
    elements.push(
      <MarkdownList key={`list-${elements.length}`} items={currentListItems} />
    );
    currentListItems = [];
  };

  const flushCodeBlock = () => {
    elements.push(
      <CodeBlock
        key={`code-${elements.length}`}
        code={codeBlockLines.join("\n")}
        lang={codeBlockLang}
      />
    );
    codeBlockLines = [];
    codeBlockLang = "";
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Check for code blocks
    if (line.trim().startsWith("```")) {
      if (inCodeBlock) {
        inCodeBlock = false;
        flushCodeBlock();
      } else {
        flushList();
        inCodeBlock = true;
        codeBlockLang = line.trim().slice(3).trim();
      }
      continue;
    }

    if (inCodeBlock) {
      codeBlockLines.push(line);
      continue;
    }

    // Check for a table: a header row followed by a |---|---| divider. Detected
    // before headings and lists because a cell may legitimately start with a
    // character either of those would claim.
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableDivider(lines[i + 1])
    ) {
      const header = splitRow(line);
      const bodyRows: string[][] = [];
      let cursor = i + 2;
      while (cursor < lines.length && lines[cursor].includes("|")) {
        bodyRows.push(splitRow(lines[cursor]));
        cursor += 1;
      }
      flushList();
      elements.push(
        <MarkdownTable key={`table-${i}`} header={header} rows={bodyRows} />
      );
      i = cursor - 1;
      continue;
    }

    // Check for headings (# headings)
    const headingMatch = line.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch && !SYMBOL_LEADING_RE.test(headingMatch[2].trim())) {
      flushList();
      const level = headingMatch[1].length;
      const headingText = headingMatch[2];
      const Tag = `h${level}` as "h1" | "h2" | "h3" | "h4" | "h5" | "h6";
      const headingClasses = [
        "", // index 0 unused
        "text-xl font-bold mt-4 mb-2 text-foreground", // h1
        "text-lg font-semibold mt-3.5 mb-1.5 text-foreground", // h2
        "text-base font-semibold mt-3 mb-1 text-foreground", // h3
        "text-sm font-semibold mt-2.5 mb-1 text-foreground", // h4
        "text-xs font-semibold mt-2 mb-1 text-foreground", // h5
        "text-xs font-semibold mt-2 mb-1 text-muted-foreground", // h6
      ][level] || "text-sm font-semibold mt-2.5 mb-1";

      elements.push(
        <Tag key={`h-${i}`} className={headingClasses}>
          {renderInline(headingText)}
        </Tag>
      );
      continue;
    }

    // Check for list items
    const listMatch = line.match(/^(\s*)([*+-]|\d+\.)\s+(.*)$/);
    if (listMatch && !SYMBOL_LEADING_RE.test(listMatch[3].trim())) {
      const indent = listMatch[1].length;
      const marker = listMatch[2];
      const text = listMatch[3];
      const type = /[*+-]/.test(marker) ? "bullet" : "ordered";

      currentListItems.push({ text, indent, type });
      continue;
    }

    // Empty line separates blocks
    if (line.trim() === "") {
      flushList();
      continue;
    }

    // Standard paragraph line
    flushList();
    elements.push(
      <p key={`p-${i}`} className="mt-2 text-[13px] leading-6 text-foreground/90 whitespace-pre-wrap">
        {renderInline(line)}
      </p>
    );
  }

  // Flush any remaining blocks
  flushList();
  if (inCodeBlock) {
    flushCodeBlock();
  }

  return <div className="space-y-1">{elements}</div>;
}
