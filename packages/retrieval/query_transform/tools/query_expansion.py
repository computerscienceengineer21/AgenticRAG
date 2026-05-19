"""
QueryExpansionTool — umbrella expansion that combines synonym + semantic variants.

Responsibility:
  - Produce a broader set of query variants by combining:
      * synonym-enriched rewrites
      * concept-level expansions
  - Appends to state.rewritten_queries (does not duplicate existing entries).

This tool is a higher-level orchestration of expansion signals already
collected by SynonymExpansionTool and SemanticExpansionTool.  It can run
standalone or after those tools to produce a final merged expansion list.
"""

from __future__ import annotations

from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class QueryExpansionTool(BaseTool):
    """
    Merges synonym and semantic expansions into the rewritten_queries list.

    This tool is intentionally LLM-free — it operates purely on state
    already populated by upstream tools, making it fast and deterministic.
    """

    name = "query_expansion"
    description = (
        "Merges synonym and semantic expansions into the rewritten_queries list."
    )

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        existing = set(state.rewritten_queries)
        added: list[str] = []

        # Incorporate semantic queries as additional rewrites
        for q in state.semantic_queries:
            if q not in existing:
                state.rewritten_queries.append(q)
                existing.add(q)
                added.append(q)

        # Build term-enriched variant from expanded_terms
        if state.expanded_terms:
            enriched = (
                f"{state.working_query} "
                + " ".join(state.expanded_terms[:5])  # cap to avoid noise
            )
            if enriched not in existing:
                state.rewritten_queries.append(enriched)
                existing.add(enriched)
                added.append(enriched)

        if added:
            state.record_transformation(
                tool_name=self.name,
                description=f"Merged {len(added)} expansion variant(s) into rewritten_queries",
                before=str(len(state.rewritten_queries) - len(added)),
                after=str(len(state.rewritten_queries)),
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_added": len(added)},
        )
