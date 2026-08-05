"""Generation that returns structured blocks alongside the prose answer.

Selected only when the query planner declared the answer worth showing — a
comparison, a trend, a breakdown, a row of headline figures. Everything else stays
prose, because a chart built from one number is worse than a sentence.

It extends :class:`StructuredGeneration` rather than replacing it: the answer text,
citations, confidence and grounding metadata are produced by exactly the same code
as an ordinary structured answer, so a presentation response degrades to a normal one
simply by losing its blocks. That is also the failure mode — if every block fails
verification, what remains *is* a normal answer.

Two rules govern the numbers, and they are the reason this file exists rather than
just a bigger prompt:

* When a table query ran, the table and chart blocks are built in Python from the
  engine's own result set. The model is never asked to transcribe a column.
* Anything the model did write is checked against the evidence, and dropped if a
  figure in it appears nowhere. See ``packages.generation.presentation``.
"""

from __future__ import annotations

import contextvars
import os
from typing import Any, Dict, List, Optional

import structlog

from packages.core.context import ExecutionContext
from packages.core.step_details import kv_section, record_step_detail, text_section
from packages.generation.presentation import (
    MAX_BLOCKS,
    blocks_from_table_result,
    normalize_blocks,
    verify_blocks,
)
from packages.generation.strategies.generation import StructuredGeneration
from packages.shared.types import Chunk, GenerationResult

logger = structlog.get_logger(__name__)

# Metadata written by TableQueryAgent onto the chunk holding a computed result set.
_TABLE_RESULT_CONTENT_TYPE = "table_query_result"

# The parent's ``execute`` reads the fields it knows about off the parsed JSON and
# drops the rest, so the blocks have to be carried out of ``_generate_with_llm``
# some other way. A ContextVar rather than an attribute on ``self``: one strategy
# instance is registered globally and serves concurrent queries, so instance state
# would let two requests overwrite each other's blocks.
_PARSED_BLOCKS: contextvars.ContextVar[Optional[List[Any]]] = contextvars.ContextVar(
    "presentation_parsed_blocks", default=None
)


class PresentationGeneration(StructuredGeneration):
    """Structured generation that also emits renderable blocks."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        # The name is what the planner selects on and what the registry keys.
        self.name = "presentation"
        self.model = str(config.get("model", os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")))
        self.max_blocks = int(config.get("max_blocks", MAX_BLOCKS))
        self.layout = str(config.get("layout", "prose"))

    async def execute(
        self,
        input_data: dict[str, Any],
        context: ExecutionContext,
    ) -> GenerationResult:
        """Generate the answer, then attach the blocks that survive verification."""
        token = _PARSED_BLOCKS.set(None)
        try:
            # The prose answer, citations and grounding all come from the inherited
            # path, so a presentation answer can never disagree with a structured one.
            result = await super().execute(input_data, context)
            raw_blocks = _PARSED_BLOCKS.get()
        finally:
            _PARSED_BLOCKS.reset(token)

        chunks = self._normalize_context(input_data.get("context", []))
        layout = str(input_data.get("presentation_layout") or self.layout)

        trusted = self._blocks_from_computed_results(chunks)
        proposed = normalize_blocks(raw_blocks, limit=self.max_blocks)

        kept, dropped = verify_blocks(
            proposed,
            evidence_texts=[chunk.content for chunk in chunks],
            trusted_blocks=trusted,
        )

        if kept:
            result.metadata["presentation"] = {"layout": layout, "blocks": kept}
        result.metadata["presentation_dropped"] = dropped

        self._record_presentation_detail(context, layout=layout, kept=kept, dropped=dropped)

        logger.info(
            "presentation_generated",
            layout=layout,
            blocks_kept=len(kept),
            blocks_dropped=len(dropped),
            from_table=len(trusted),
        )
        return result

    async def _generate_with_llm(self, prompt: str, chunks: List[Chunk], **kwargs: Any):
        """Parse as the parent does, then carry the blocks out for verification."""
        parsed = await super()._generate_with_llm(prompt, chunks, **kwargs)
        if isinstance(parsed, dict):
            _PARSED_BLOCKS.set(parsed.get("presentation_blocks"))
        return parsed

    # ------------------------------------------------------------------
    # Blocks the model is not trusted to write
    # ------------------------------------------------------------------

    @staticmethod
    def _blocks_from_computed_results(chunks: List[Chunk]) -> List[Dict[str, Any]]:
        """Build blocks from any table-query result already in the evidence.

        The table agent prepends a chunk carrying the columns and rows it computed.
        Rendering those directly is the difference between a chart that is plausible
        and one that is exactly the query's answer.
        """
        blocks: List[Dict[str, Any]] = []
        for chunk in chunks:
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            if metadata.get("content_type") != _TABLE_RESULT_CONTENT_TYPE:
                continue
            columns = metadata.get("table_result_columns")
            rows = metadata.get("table_result_rows")
            if not isinstance(columns, list) or not isinstance(rows, list):
                continue
            blocks.extend(
                blocks_from_table_result(
                    columns,
                    rows,
                    title=str(metadata.get("table_caption") or "Computed result"),
                )
            )
        return blocks[:MAX_BLOCKS]

    # ------------------------------------------------------------------
    # Prompting
    # ------------------------------------------------------------------

    def _build_system_prompt(
        self,
        *,
        allow_markdown_links: bool,
        response_style: str,
    ) -> str:
        """Extend the structured schema with a blocks array.

        The instruction not to invent figures is repeated here even though
        verification enforces it, because a dropped block is a worse outcome than a
        block that was never proposed — the user simply sees less.
        """
        base = super()._build_system_prompt(
            allow_markdown_links=allow_markdown_links,
            response_style=response_style,
        )
        return (
            base
            + ' Also include "presentation_blocks": an array of at most '
            f"{self.max_blocks} objects rendering the answer's structured data. "
            'Each block is {"kind": "kpi"|"bar"|"line"|"table"|"comparison"'
            '|"timeline"|"callout", "title": string, "source_chunk_ids": [chunk_id]} '
            'plus, per kind: kpi {"label","value","delta"}; '
            'bar/line {"x_label","y_label","series":[{"name","points":[{"x","y"}]}]}; '
            'table/comparison {"columns":[string],"rows":[[string]]}; '
            'timeline {"events":[{"date","label"}]}; callout {"text","tone"}. '
            "Every figure in every block must be copied from the sources exactly as "
            "written. Never calculate, round, rescale or estimate a number for a "
            "block. If the sources do not state a figure, omit the block. "
            "Return an empty array when the answer has no structured data."
        )

    # ------------------------------------------------------------------
    # Inspector
    # ------------------------------------------------------------------

    def _record_presentation_detail(
        self,
        context: Optional[ExecutionContext],
        *,
        layout: str,
        kept: List[Dict[str, Any]],
        dropped: List[Dict[str, str]],
    ) -> None:
        """Publish what was rendered and, more usefully, what was withheld."""
        import json

        sections = [
            kv_section(
                "Presentation",
                {
                    "Layout": layout,
                    "Blocks rendered": len(kept),
                    "Blocks dropped": len(dropped),
                    "Kinds": [block.get("kind") for block in kept] or None,
                },
            ),
            text_section(
                "Blocks rendered", json.dumps(kept, indent=2, default=str) if kept else None
            ),
            text_section(
                "Blocks withheld",
                (
                    "\n".join(f"{entry['title']} — {entry['reason']}" for entry in dropped)
                    if dropped
                    else None
                ),
            ),
        ]
        record_step_detail(context, sections=sections, agent_name="GenerationAgent")
