"use client";

import { ExternalLink } from "lucide-react";

import { queryRequestsLinks } from "@/lib/link-intent";
import type { Citation, CitationLink } from "@/lib/types";

function collectCitationLinks(citations: Citation[] | undefined): CitationLink[] {
  if (!citations?.length) return [];

  const seen = new Set<string>();
  const links: CitationLink[] = [];

  for (const citation of citations) {
    const primary = citation.source_url?.trim();
    if (primary && !seen.has(primary)) {
      seen.add(primary);
      links.push({
        text: citation.filename ? `Open ${citation.filename}` : "Open source page",
        href: primary,
      });
    }

    for (const link of citation.links ?? []) {
      const href = link.href?.trim();
      const text = link.text?.trim();
      if (!href || !text || seen.has(href)) continue;
      seen.add(href);
      links.push({ text, href });
    }
  }

  return links;
}

export function CitationLinks({
  citations,
  query,
}: {
  citations?: Citation[];
  query?: string;
}) {
  if (!queryRequestsLinks(query)) return null;

  const links = collectCitationLinks(citations);
  if (!links.length) return null;

  return (
    <div className="ml-9 space-y-2">
      <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
        Source links
      </p>
      <div className="flex flex-wrap gap-2">
        {links.map((link) => (
          <a
            key={link.href}
            href={link.href}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-full border border-border bg-muted/40 px-3 py-1.5 text-[12px] text-primary transition-colors hover:border-primary/30 hover:bg-primary/10"
          >
            <ExternalLink className="h-3 w-3 shrink-0" />
            <span className="max-w-[260px] truncate">{link.text}</span>
          </a>
        ))}
      </div>
    </div>
  );
}
