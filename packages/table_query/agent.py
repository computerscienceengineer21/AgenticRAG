"""Agent that answers tabular questions by querying a table instead of reading it.

Sits between reranking and generation. When retrieval surfaced a queryable table,
this agent asks an LLM for one SQL statement, validates and executes it against an
ephemeral in-memory relation, and appends the computed rows to the evidence pool.

It does **not** write the answer. The result becomes another grounded chunk, so the
existing generation prompt still produces the prose and citations stay honest —
a computed number arrives with the SQL that produced it, which makes it auditable
rather than a figure of unknown provenance.

The agent is a no-op when nothing in the retrieved set is a queryable table, so it
can sit unconditionally in the plan and cost a function call on prose questions.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

import structlog

from packages.core.agents.base import BaseAgent, Tool
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.core.step_details import (
    code_section,
    current_step_id,
    kv_section,
    record_step_detail,
    table_section,
    text_section,
)
from packages.core.step_events import emit_step_event
from packages.observability.decorators import trace_agent
from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.llm.factory import LLMClientFactory
from packages.retrieval.query_transform.schemas import LLMProviderConfig
from packages.shared.types import AgentInput, AgentResult, Chunk
from packages.table_query.catalog import CatalogEntry, find_queryable_tables
from packages.table_query.engine import (
    QueryResult,
    RELATION_NAME,
    TableProfile,
    profile_table,
    result_to_markdown,
    run_table_query,
)
from packages.table_query.prompts import build_sql_prompt

logger = structlog.get_logger(__name__)

_UNANSWERABLE = "unanswerable"

# Shared by the timeline event and the detail payload so a click on this row
# finds the SQL and the rows it returned.
_STEP_ID = "table-query"


class TableQueryAgent(BaseAgent):
    """Answers aggregate and lookup questions by running SQL over a table.

    Retrieval cannot compute. "What is the average fee across tenures" or "which
    tenure pays most" are arithmetic over a whole column, and no amount of chunking
    or reranking produces them — nor will a large table fit in a context window.
    This agent closes that gap while leaving the answer itself to the grounded
    generator.
    """

    def __init__(
        self,
        llm_config: LLMProviderConfig,
        tool_registry: ToolRegistry | None = None,
        metrics_collector: MetricsCollector | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        """Initialize the table query agent.

        Args:
            llm_config: Provider config for the question-to-SQL call.
            tool_registry: Registry required by :class:`BaseAgent`.
            metrics_collector: Optional metrics collector.
            llm_client: Pre-built client; an injection seam for tests.
        """
        super().__init__(
            name="TableQueryAgent",
            capabilities=[
                AgentCapability(
                    name="table_query",
                    supported_tasks=["table_query", "aggregation", "tabular_lookup"],
                )
            ],
            tool_registry=tool_registry or ToolRegistry(),
            metrics_collector=metrics_collector,
        )
        self._llm_config = llm_config
        self._llm_client = llm_client

    @property
    def llm(self) -> BaseLLMClient:
        """Lazily build the LLM client so construction stays cheap."""
        if self._llm_client is None:
            self._llm_client = LLMClientFactory.create(self._llm_config)
        return self._llm_client

    @trace_agent(name="TableQueryAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Tool | None,
    ) -> AgentResult:
        """Augment the retrieved chunks with a computed result set, if applicable.

        Args:
            input_data: ``data`` carries ``query`` (the question text) and
                ``context``/``chunks`` (the reranked chunks).
            context: Execution context, carrying the step listener.
            tool: Unused.

        Returns:
            ``AgentResult`` whose data is the chunk list — unchanged when no
            queryable table is in play, otherwise with one result chunk appended.
        """
        _ = tool
        payload = input_data.data if isinstance(input_data.data, dict) else {}
        chunks = self._chunks_from(payload)
        question = self._question_from(payload)

        if not self._enabled():
            return AgentResult(success=True, data=chunks, metadata={"table_query": {"ran": False, "reason": "disabled"}})

        tables = find_queryable_tables(chunks)
        if not tables or not question:
            # The common case for a prose question: cost one call and get out.
            return AgentResult(
                success=True,
                data=chunks,
                metadata={"table_query": {"ran": False, "reason": "no_queryable_table"}},
            )

        entry = tables[0]
        step_id = self._step_id(context)
        await emit_step_event(
            context,
            {
                "type": "step_start",
                "agent_name": self.name,
                "step_id": step_id,
                # No label: the orchestrator already named this row, and a second
                # name for the same work is what produced two rows. The detail is
                # the part worth contributing — it says what is being queried.
                "detail": f"Querying {entry.caption or 'a table'} with SQL.",
            },
        )
        started = time.perf_counter()

        # Read once, before generation: the model needs the real DuckDB types to
        # write a valid comparison, and the inspector shows the same profile so a
        # reader sees exactly what the model was told.
        profile = profile_table(entry.artifact_path)
        sql = await self._generate_sql(question, entry, context, profile)
        result = (
            run_table_query(entry.artifact_path, sql)
            if sql
            else QueryResult(error="No SQL was produced.")
        )
        duration_ms = int((time.perf_counter() - started) * 1000)

        report: Dict[str, Any] = {
            "ran": True,
            "table_id": entry.table_id,
            "sql": result.sql or sql,
            "row_count": result.row_count,
            "truncated": result.truncated,
        }
        if not result.ok:
            report["error"] = result.error

        self._record_detail(
            context,
            [
                # Never allowed to vanish: on the "no SQL was produced" path both
                # `result.sql` and `sql` are empty, and a step detail that shows
                # neither the query nor a reason is useless.
                code_section(
                    "SQL fired",
                    result.sql or sql or "The model produced no usable SQL.",
                ),
                kv_section(
                    "Result",
                    {
                        "Rows returned": result.row_count,
                        "Result truncated": result.truncated,
                        "Duration": f"{duration_ms} ms",
                    },
                ),
                table_section(
                    "Rows returned",
                    result.columns,
                    result.rows,
                    empty_note=(
                        "The query returned no rows."
                        if result.ok
                        else "The query failed before returning any rows — see Error below."
                    ),
                ),
                text_section("Error", result.error),
            ],
        )

        await emit_step_event(
            context,
            {
                "type": "step_complete",
                "agent_name": self.name,
                "step_id": step_id,
                "detail": (
                    f"{result.row_count} row(s) computed."
                    if result.ok
                    else "Falling back to the retrieved text."
                ),
                "success": bool(result.ok),
                "duration_ms": duration_ms,
                **({"error": result.error} if not result.ok else {}),
            },
        )

        if not result.ok or not result.rows:
            # Leave the evidence untouched; the retrieved table text is still there.
            return AgentResult(success=True, data=chunks, metadata={"table_query": report})

        # Prepended, not appended. `_build_context_block` fills a character budget
        # in order and stops (generation.py: `if total_chars + len(piece) >
        # max_context_chars: break`), and that budget defaults to 4000 while a
        # single table chunk may be 4000 on its own. Appended, the computed answer
        # was silently truncated away and the model reported having no data.
        evidence = self._result_chunk(entry, result)
        kept = self._cap_per_table(chunks)
        report["chunks_capped"] = len(chunks) - len(kept)
        return AgentResult(
            success=True,
            data=[evidence] + kept,
            metadata={"table_query": report},
        )

    @staticmethod
    def _cap_per_table(chunks: List[Any]) -> List[Any]:
        """Limit how many chunks from one table reach the generation context.

        Row-level indexing makes it easy for a single wide table to fill the
        retrieved set. Because ``_build_context_block`` consumes a character budget
        in rank order and then stops, an uncapped table evicts every other piece of
        evidence — the question about the table gets answered, and any other part of
        the question silently loses its sources.

        Rank order is preserved, so the highest-scoring rows survive.
        """
        try:
            from packages.shared.config import get_settings

            limit = int(get_settings().table.row_context_max_chunks)
        except Exception:
            limit = 5
        if limit <= 0:
            return list(chunks)

        seen: Dict[str, int] = {}
        kept: List[Any] = []
        for chunk in chunks:
            meta = getattr(chunk, "metadata", None) or {}
            table_id = meta.get("table_id")
            if not table_id:
                kept.append(chunk)
                continue
            count = seen.get(str(table_id), 0)
            if count >= limit:
                continue
            seen[str(table_id)] = count + 1
            kept.append(chunk)
        return kept

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _enabled() -> bool:
        try:
            from packages.shared.config import get_settings

            return bool(get_settings().table.query_enabled)
        except Exception:
            return True

    @staticmethod
    def _step_id(context: ExecutionContext | None) -> str:
        """The one timeline row this agent's work belongs to.

        The orchestrator already emits a plan-step row for this agent, so emitting
        under a private id produced two rows describing the same query. Everything
        — events and detail alike — goes to the orchestrator's row; the private id
        is only the fallback for running the agent outside a plan.
        """
        return current_step_id(context) or _STEP_ID

    def _record_detail(
        self,
        context: ExecutionContext | None,
        sections: List[Any],
    ) -> None:
        """Publish detail to this agent's timeline row."""
        record_step_detail(
            context,
            step_id=self._step_id(context),
            agent_name=self.name,
            sections=sections,
        )

    @staticmethod
    def _chunks_from(payload: Dict[str, Any]) -> List[Any]:
        for key in ("context", "chunks"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return []

    @staticmethod
    def _question_from(payload: Dict[str, Any]) -> str:
        query = payload.get("query")
        if isinstance(query, str):
            return query.strip()
        text = getattr(query, "text", None)
        return text.strip() if isinstance(text, str) else ""

    async def _generate_sql(
        self,
        question: str,
        entry: CatalogEntry,
        context: ExecutionContext | None = None,
        profile: TableProfile | None = None,
    ) -> Optional[str]:
        """Ask the model for one SQL statement over the table's schema."""
        prompt = build_sql_prompt(question, entry.prompt_schema(), profile)
        # Recorded before the call so the inspector shows the prompt, the types
        # and the data even when generation fails and no SQL ever exists.
        self._record_detail(
            context,
            [
                kv_section(
                    "Table",
                    {
                        "Caption": entry.caption,
                        "Table id": entry.table_id,
                        "Document": entry.document_id,
                        "Page": entry.page,
                        "Rows": profile.row_count if profile and profile.ok else None,
                    },
                ),
                table_section(
                    "Column types",
                    ["Column", "DuckDB type"],
                    [[name, dtype] for name, dtype in (profile.columns if profile else [])],
                    empty_note=(
                        f"The table could not be profiled: {profile.error}"
                        if profile and profile.error
                        else "No column types were read from the table."
                    ),
                ),
                table_section(
                    "Sample rows",
                    profile.sample_columns if profile else None,
                    profile.sample_rows if profile else None,
                    empty_note="No sample rows could be read from the table.",
                ),
                code_section("Schema given to the model", entry.prompt_schema(), language="text"),
                text_section("SQL prompt", prompt),
            ],
        )
        try:
            response = await self.llm.complete(
                prompt,
                system_prompt=(
                    "You write a single read-only DuckDB SELECT statement. "
                    "Output SQL only."
                ),
            )
        except Exception as exc:
            logger.warning("table_query_sql_generation_failed", error=str(exc))
            self._record_detail(
                context, [text_section("SQL generation failed", str(exc))]
            )
            return None

        sql = (getattr(response, "content", "") or "").strip()
        if not sql or _UNANSWERABLE in sql.lower():
            # The rejected text is the only explanation of why no query ran, so
            # it is shown rather than silently dropped.
            self._record_detail(
                context,
                [
                    text_section(
                        "Model output (rejected)",
                        sql or "The model returned nothing.",
                    )
                ],
            )
            return None
        return sql

    def _result_chunk(self, entry: CatalogEntry, result: QueryResult) -> Chunk:
        """Wrap a result set as a grounded chunk, carrying the SQL that produced it."""
        markdown = result_to_markdown(result)
        header = f"Computed from table: {entry.caption or entry.table_id}"
        content = f"{header}\nSQL: {result.sql}\n\n{markdown}"
        metadata: Dict[str, Any] = {
            "content_type": "table_query_result",
            "table_id": entry.table_id,
            "document_id": entry.document_id,
            "table_sql": result.sql,
        }
        if entry.caption:
            metadata["table_caption"] = entry.caption
        if entry.page:
            metadata["page_start"] = entry.page
            metadata["page_end"] = entry.page
        return Chunk(
            id=str(uuid.uuid4()),
            content=content,
            document_id=entry.document_id or "table-query",
            chunk_index=0,
            metadata=metadata,
        )
