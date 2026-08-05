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

import asyncio
import time
import uuid
from dataclasses import dataclass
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
from packages.table_query.prompts import build_sql_prompt, build_sql_retry_prompt

logger = structlog.get_logger(__name__)

_UNANSWERABLE = "unanswerable"

# Shared by the timeline event and the detail payload so a click on this row
# finds the SQL and the rows it returned.
_STEP_ID = "table-query"


@dataclass
class _TableOutcome:
    """What one table gave back for the question."""

    entry: CatalogEntry
    sql: str
    result: QueryResult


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

        tables = self._select_tables(find_queryable_tables(chunks), payload)
        if not tables or not question:
            # The common case for a prose question: cost one call and get out.
            return AgentResult(
                success=True,
                data=chunks,
                metadata={"table_query": {"ran": False, "reason": "no_queryable_table"}},
            )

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
                "detail": f"Querying {tables[0].caption or 'a table'} with SQL.",
            },
        )
        started = time.perf_counter()

        outcomes, attempts = await self._query_all_tables(tables, question, context)
        answered = [o for o in outcomes if o.result.ok and o.result.rows]
        duration_ms = int((time.perf_counter() - started) * 1000)

        # The first table that answered leads the report. The orchestrator's
        # step-detail fallback reads `table_id`/`row_count`/`truncated` directly, so
        # those keys keep describing one table even though several may have run.
        primary = answered[0] if answered else None
        report: Dict[str, Any] = {
            "ran": True,
            "table_id": primary.entry.table_id if primary else None,
            "sql": primary.sql if primary else None,
            "row_count": primary.result.row_count if primary else 0,
            "truncated": primary.result.truncated if primary else False,
            "tables_tried": attempts,
            "tables_answered": [
                {
                    "table_id": outcome.entry.table_id,
                    "sql": outcome.sql,
                    "row_count": outcome.result.row_count,
                }
                for outcome in answered
            ],
        }
        if not answered:
            # Why nothing was computed is the most useful thing this step can say.
            report["error"] = (
                "; ".join(a["outcome"] for a in attempts if a["outcome"] != "no rows returned")
                or "No table returned any rows."
            )

        self._record_detail(
            context,
            [
                kv_section(
                    "Result",
                    {
                        "Tables queried": len(attempts),
                        "Tables that answered": len(answered),
                        "Rows computed": sum(o.result.row_count for o in answered),
                        "Duration": f"{duration_ms} ms",
                    },
                ),
                # Which candidates were considered and what each gave back. Without
                # it, "the answer came from the wrong table" is invisible.
                table_section(
                    "Tables considered",
                    ["Table", "Outcome"],
                    [[a["table"], a["outcome"]] for a in attempts],
                    empty_note="No table was in play.",
                ),
                # Never allowed to vanish: when nothing answered, both the SQL and
                # the rows are empty, and a step detail showing neither the query nor
                # a reason is useless.
                code_section(
                    "SQL fired",
                    self._sql_fired(outcomes),
                ),
                *self._rows_sections(outcomes),
            ],
        )

        await emit_step_event(
            context,
            {
                "type": "step_complete",
                "agent_name": self.name,
                "step_id": step_id,
                "detail": self._completion_detail(answered),
                "success": bool(answered),
                "duration_ms": duration_ms,
            },
        )

        if not answered:
            # Leave the evidence untouched; the retrieved table text is still there.
            return AgentResult(success=True, data=chunks, metadata={"table_query": report})

        # Prepended, not appended. `_build_context_block` fills a character budget
        # in order and stops (generation.py: `if total_chars + len(piece) >
        # max_context_chars: break`), and that budget defaults to 4000 while a
        # single table chunk may be 4000 on its own. Appended, the computed answer
        # was silently truncated away and the model reported having no data.
        evidence = self._result_chunks(answered)
        kept = self._cap_per_table(chunks)
        report["chunks_capped"] = len(chunks) - len(kept)
        return AgentResult(
            success=True,
            data=evidence + kept,
            metadata={"table_query": report},
        )

    @staticmethod
    def _completion_detail(answered: List["_TableOutcome"]) -> str:
        """The one line the timeline row shows once this step finishes."""
        if not answered:
            return "Falling back to the retrieved text."
        rows = sum(outcome.result.row_count for outcome in answered)
        if len(answered) == 1:
            return f"{rows} row(s) computed."
        return f"{rows} row(s) computed from {len(answered)} tables."

    @staticmethod
    def _sql_fired(outcomes: List["_TableOutcome"]) -> str:
        """Every statement actually sent, successful or not.

        A failed statement is the one a reader most needs to see, so this renders
        from all outcomes rather than only the ones that returned rows.
        """
        written = [outcome for outcome in outcomes if outcome.sql]
        if not written:
            return "The model produced no usable SQL."
        if len(written) == 1:
            # The common single-table case stays a bare statement.
            return written[0].sql
        return "\n\n".join(
            f"-- {o.entry.caption or o.entry.table_id}\n{o.sql}" for o in written
        )

    @staticmethod
    def _rows_sections(outcomes: List["_TableOutcome"]) -> List[Any]:
        """Render each table's rows for the inspector.

        The first keeps the plain "Rows returned" title so the single-table case —
        still the overwhelmingly common one — reads exactly as it always has; any
        further tables are named, because with several in play "which table is this?"
        is the first question a reader has.
        """
        if not outcomes:
            return [
                table_section(
                    "Rows returned",
                    None,
                    None,
                    empty_note="No table was queried.",
                )
            ]

        sections: List[Any] = []
        for index, outcome in enumerate(outcomes):
            title = (
                "Rows returned"
                if index == 0
                else f"Rows returned — {outcome.entry.caption or outcome.entry.table_id}"
            )
            sections.append(
                table_section(
                    title,
                    outcome.result.columns,
                    outcome.result.rows,
                    empty_note=(
                        "The query returned no rows."
                        if outcome.result.ok
                        else "The query failed before returning any rows — see Error below."
                    ),
                )
            )
        # The error belongs with the rows it explains, and only the failures have one.
        for outcome in outcomes:
            if not outcome.result.ok and outcome.result.error:
                sections.append(text_section("Error", outcome.result.error))
                break
        return sections

    @staticmethod
    def _select_tables(
        tables: List[CatalogEntry],
        payload: Dict[str, Any],
    ) -> List[CatalogEntry]:
        """Order the candidate tables, honouring an explicitly planned one first.

        A planner that has seen the corpus digest knows which table bears on the
        question; retrieval rank is a much weaker signal, and on a document holding
        nineteen tables it is routinely wrong. When the plan names a table, that one
        leads. A named table absent from the retrieved set is logged and ignored
        rather than treated as an error — the plan was made before retrieval ran, so
        it can legitimately name a table this pass did not surface.
        """
        if not tables:
            return []

        planned = payload.get("table_id")
        ordered = list(tables)

        if planned:
            wanted = str(planned)
            chosen = [entry for entry in ordered if entry.table_id == wanted]
            if chosen:
                ordered = chosen + [e for e in ordered if e.table_id != wanted]
            else:
                # The plan is made before retrieval runs, so it may legitimately name
                # a table this pass did not surface. Resolve it from the catalog the
                # caller supplied rather than dropping the planner's choice.
                catalog = [
                    entry
                    for entry in find_queryable_tables(payload.get("catalog") or [])
                    if entry.table_id == wanted
                ]
                if catalog:
                    ordered = catalog + ordered
                else:
                    logger.info(
                        "table_query_planned_table_unavailable",
                        table_id=wanted,
                        available=[e.table_id for e in ordered],
                    )

        return ordered[: TableQueryAgent._max_tables()]

    @staticmethod
    def _max_tables() -> int:
        try:
            from packages.shared.config import get_settings

            return max(1, int(get_settings().table.query_max_tables))
        except Exception:
            return 8

    async def _query_all_tables(
        self,
        tables: List[CatalogEntry],
        question: str,
        context: ExecutionContext | None,
    ) -> tuple[List["_TableOutcome"], List[Dict[str, str]]]:
        """Query every candidate table concurrently and report what each gave back.

        A question is not obliged to live in one table — "how did fee income compare
        with headcount" spans two — and answering from whichever table ranked first
        silently drops the rest. Every candidate is asked, and every one that returns
        rows becomes evidence.

        This is affordable because the SQL prompt already tells the model to return
        ``SELECT 'unanswerable' AS note`` when the columns cannot answer the
        question, so an irrelevant table costs one generation call and contributes
        nothing. Concurrency keeps the wall-clock cost close to a single table's.

        Returns:
            ``(outcomes, attempts)`` — every table's outcome in *candidate* order
            rather than completion order, so the inspector reads deterministically,
            and a one-line record per table. A statement that failed is kept: it is
            the one a reader most needs to see.
        """
        results = await asyncio.gather(
            *(self._query_one_table(entry, question, context) for entry in tables),
            return_exceptions=True,
        )

        outcomes: List[_TableOutcome] = []
        attempts: List[Dict[str, str]] = []

        for entry, outcome in zip(tables, results, strict=True):
            label = entry.caption or entry.table_id

            if isinstance(outcome, BaseException):
                # One table raising must not lose the others' answers.
                logger.warning(
                    "table_query_candidate_failed",
                    table_id=entry.table_id,
                    error=str(outcome)[:200],
                )
                attempts.append({"table": label, "outcome": f"error: {outcome}"[:200]})
                continue

            outcomes.append(outcome)
            if outcome.result.ok and outcome.result.rows:
                attempts.append(
                    {"table": label, "outcome": f"{outcome.result.row_count} row(s)"}
                )
            else:
                attempts.append(
                    {
                        "table": label,
                        "outcome": (
                            f"error: {outcome.result.error}"[:200]
                            if not outcome.result.ok
                            else "no rows returned"
                        ),
                    }
                )

        return outcomes, attempts

    async def _query_one_table(
        self,
        entry: CatalogEntry,
        question: str,
        context: ExecutionContext | None,
    ) -> "_TableOutcome":
        """Profile, generate, run, and correct once — for a single table."""
        # Read before generation: the model needs the real DuckDB types to write a
        # valid comparison, and the inspector shows the same profile so a reader
        # sees exactly what the model was told.
        profile = profile_table(entry.artifact_path)
        sql = await self._generate_sql(question, entry, context, profile)
        result = (
            run_table_query(entry.artifact_path, sql)
            if sql
            else QueryResult(error="No SQL was produced.")
        )

        # One correction attempt. A binder error names the column and type it could
        # not use, which is far more actionable than re-asking the same question and
        # hoping the next guess differs.
        if sql and not result.ok:
            retried = await self._retry_sql(
                question, entry, context, profile, sql, result.error or ""
            )
            if retried is not None:
                sql, result = retried

        return _TableOutcome(entry=entry, sql=sql or "", result=result)

    async def _retry_sql(
        self,
        question: str,
        entry: CatalogEntry,
        context: ExecutionContext | None,
        profile: TableProfile | None,
        failed_sql: str,
        error: str,
    ) -> Optional[tuple[str, QueryResult]]:
        """Re-prompt once with the failing statement and the database's message."""
        prompt = build_sql_retry_prompt(
            question, entry.prompt_schema(), failed_sql, error, profile
        )
        try:
            response = await self.llm.complete(
                prompt,
                system_prompt=(
                    "You correct a single read-only DuckDB SELECT statement. "
                    "Output SQL only."
                ),
            )
        except Exception as exc:
            logger.warning("table_query_sql_retry_failed", error=str(exc))
            return None

        corrected = (getattr(response, "content", "") or "").strip()
        if not corrected or _UNANSWERABLE in corrected.lower():
            return None

        result = run_table_query(entry.artifact_path, corrected)
        self._record_detail(
            context,
            [
                text_section("First attempt failed", f"{failed_sql}\n\n{error}"),
                code_section("Corrected SQL", corrected),
            ],
        )
        logger.info(
            "table_query_sql_retried",
            table_id=entry.table_id,
            recovered=bool(result.ok),
        )
        return corrected, result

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

    def _result_chunks(self, answered: List["_TableOutcome"]) -> List[Chunk]:
        """Render every answering table, within one shared row budget.

        Each result chunk is prepended ahead of the retrieved passages, so together
        they can consume the whole generation context and evict the prose the answer
        also needs. The budget is shared and spent on the *smallest* results first,
        so one wide table cannot starve the others — losing a rows-to-render cap on a
        large aggregate is far cheaper than losing a small table's answer entirely.
        """
        budget = self._total_row_limit()
        remaining = budget
        allowances: Dict[int, int] = {}

        # Smallest first, each taking an equal share of what is left. A result that
        # fits comfortably takes only what it needs and returns the rest.
        for position in sorted(
            range(len(answered)), key=lambda i: answered[i].result.row_count
        ):
            share = max(1, remaining // max(1, len(answered) - len(allowances)))
            take = min(answered[position].result.row_count, share)
            allowances[position] = take
            remaining -= take

        return [
            self._result_chunk(outcome.entry, outcome.result, max_rows=allowances[index])
            for index, outcome in enumerate(answered)
        ]

    @staticmethod
    def _total_row_limit() -> int:
        try:
            from packages.shared.config import get_settings

            return max(1, int(get_settings().table.sql_total_row_limit))
        except Exception:
            return 50

    def _result_chunk(
        self,
        entry: CatalogEntry,
        result: QueryResult,
        *,
        max_rows: int = 50,
    ) -> Chunk:
        """Wrap a result set as a grounded chunk, carrying the SQL that produced it."""
        markdown = result_to_markdown(result, max_rows=max_rows)
        header = f"Computed from table: {entry.caption or entry.table_id}"
        content = f"{header}\nSQL: {result.sql}\n\n{markdown}"
        metadata: Dict[str, Any] = {
            "content_type": "table_query_result",
            "table_id": entry.table_id,
            "document_id": entry.document_id,
            "table_sql": result.sql,
            # The result set kept in structured form, not only as the markdown above.
            # A presentation block built from these cells is the engine's own output;
            # rebuilt from the rendered markdown it would be a transcription, with
            # every chance to go wrong that transcription implies.
            "table_result_columns": list(result.columns),
            "table_result_rows": [
                ["" if cell is None else str(cell) for cell in row] for row in result.rows
            ],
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
