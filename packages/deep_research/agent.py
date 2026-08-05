"""Deep research agent — iterative plan → retrieve → reflect → derive.

Runs only when the normal single-pass pipeline failed to answer (see
``GlobalOrchestrator._should_escalate``). Each hop asks an LLM what to look up
next, retrieves for those sub-questions through the existing ``RetrievalAgent``
and ``ReRankingAgent``, and reflects on what is still missing. The accumulated
evidence is then synthesized into an answer that may contain values *derived*
from the retrieved facts rather than quoted verbatim.

The loop is bounded by four independent stop conditions — configured depth (hard
capped at :data:`~packages.deep_research.schemas.HARD_DEPTH_CAP`), a total
retrieval-hop budget, a wall-clock budget, and an evidence-stagnation check — so
it terminates even if the planner keeps asking for more work.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Sequence
from typing import Any

import structlog

from packages.core.agents.base import BaseAgent, Tool
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.core.step_details import (
    chunks_section,
    kv_section,
    record_step_detail,
    table_section,
    text_section,
)
from packages.core.step_events import emit_step_event
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.deep_research.loop import (
    budget_for,
    hop_waves,
    reflection_enabled,
    sub_questions_for,
    table_steps_for,
)
from packages.deep_research.prompts import (
    DEEP_PLAN_PROMPT,
    DEEP_PLAN_SYSTEM_PROMPT,
    DEEP_REFLECT_PROMPT,
    DEEP_REFLECT_SYSTEM_PROMPT,
    DEEP_SYNTHESIS_PROMPT,
    DEEP_SYNTHESIS_SYSTEM_PROMPT,
    render_symbol_instruction,
)
from packages.deep_research.schemas import (
    DeepPlan,
    DeepReflection,
    DeepResearchReport,
    DeepSynthesis,
    HopRecord,
    SubQuestion,
)
from packages.generation.strategies.generation import StructuredGeneration
from packages.numeric.evaluate import evaluate
from packages.numeric.quantity import parse_quantity
from packages.observability.decorators import trace_agent
from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.llm.factory import LLMClientFactory
from packages.retrieval.query_transform.schemas import (
    LLMProviderConfig,
    PlanApproach,
    RetrievalPlan,
)
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.shared.types import (
    AgentInput,
    AgentResult,
    Chunk,
    GenerationResult,
    Query,
    RetrievalResult,
)

logger = structlog.get_logger(__name__)

# Rendered into prompts when a section has nothing in it yet.
_NONE_YET = "(nothing yet)"

# The escalation row the orchestrator opens for this agent. It is not a plan step,
# so nothing sets `current_step_id` around it — the id has to be named explicitly
# for the run's plan and outcome to reach that row's detail view.
_ENGAGED_STEP_ID = "deep-engaged"


def _humanize(value: str | None) -> str | None:
    """Render a snake_case trigger or stop reason as ordinary words."""
    return value.replace("_", " ") if value else None


def _enum_text(value: Any) -> str | None:
    """Render an enum-or-string field as the plain value the UI should show."""
    if value is None:
        return None
    if hasattr(value, "value"):
        return str(value.value)
    return str(value).split(".")[-1]

# Placeholder the synthesis prompt asks the model to leave where a computed figure
# belongs. Angle brackets rather than braces because the prompt is a .format()
# template and brace tokens would be mangled during rendering.
_RESULT_TOKEN_RE = re.compile(r"<<\s*RESULT\s*>>", re.IGNORECASE)

# Models sometimes write the schema field name where the figure belongs, producing
# "the total ... is computation". Only matched after a copula, so ordinary prose such
# as "the computation of interest" is left alone.
_FIELD_NAME_AS_PLACEHOLDER_RE = re.compile(
    r"\b(is|was|are|were|totals?|equals?|comes to|amounts to)\s+computation\b",
    re.IGNORECASE,
)


class DeepResearchAgent(BaseAgent):
    """Multi-hop research agent for questions normal RAG could not answer.

    Attributes:
        retrieval_agent: Reused for every sub-question retrieval.
        reranking_agent: Reused to reorder each sub-question's candidate pool.
        config: Bounds and budgets for the loop.
    """

    def __init__(
        self,
        retrieval_agent: RetrievalAgent,
        reranking_agent: ReRankingAgent,
        llm_config: LLMProviderConfig,
        config: DeepResearchRuntimeConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        metrics_collector: MetricsCollector | None = None,
        llm_client: BaseLLMClient | None = None,
        table_query_agent: Any | None = None,
    ) -> None:
        """Initialize the deep research agent.

        Args:
            retrieval_agent: Agent used to retrieve per sub-question.
            reranking_agent: Agent used to rerank each sub-question's pool.
            llm_config: Provider config for the planning/reflection/synthesis calls.
            config: Loop bounds; defaults are read from settings by the caller.
            tool_registry: Registry required by :class:`BaseAgent`.
            metrics_collector: Optional metrics collector.
            llm_client: Pre-built client; primarily an injection seam for tests.
            table_query_agent: Optional ``TableQueryAgent``. Without it the loop can
                only search text, so a planned table step degrades to retrieval —
                which is what this loop did before it could compute at all.
        """
        super().__init__(
            name="DeepResearchAgent",
            capabilities=[
                AgentCapability(
                    name="deep_research",
                    supported_tasks=["deep_research", "multi_hop_qa", "derived_value"],
                )
            ],
            tool_registry=tool_registry or ToolRegistry(),
            metrics_collector=metrics_collector,
        )
        self.retrieval_agent = retrieval_agent
        self.reranking_agent = reranking_agent
        self.table_query_agent = table_query_agent
        self.config = config or DeepResearchRuntimeConfig()
        self._llm_config = llm_config
        self._llm_client = llm_client
        # StructuredGeneration is used purely as a bag of tested formatting
        # helpers (context block, citations, chunk-id resolution). Its prompts
        # and execute() are never invoked from here.
        self._fmt = StructuredGeneration(
            config={"model": llm_config.model, "temperature": llm_config.temperature}
        )

    @property
    def llm(self) -> BaseLLMClient:
        """Lazily build the LLM client so construction stays cheap."""
        if self._llm_client is None:
            self._llm_client = LLMClientFactory.create(self._llm_config)
        return self._llm_client

    @trace_agent(name="DeepResearchAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Tool | None,
    ) -> AgentResult:
        """Run the deep research loop and synthesize an answer.

        Args:
            input_data: ``data`` is a payload dict carrying ``query`` (:class:`Query`),
                ``seed_chunks``, ``trigger_reason``, ``response_style`` and
                ``retrieval_strategy``.
            context: Execution context, carrying the stores and step listener.
            tool: Unused; the loop drives agents directly.

        Returns:
            ``AgentResult`` whose ``data`` is a :class:`GenerationResult` shaped
            exactly like the normal generation path, and whose metadata carries
            the ``deep_research`` report.
        """
        _ = tool
        payload = input_data.data if isinstance(input_data.data, dict) else {}
        query = payload.get("query")
        if not isinstance(query, Query):
            return AgentResult(
                success=False,
                data=None,
                error="DeepResearchAgent expects payload['query'] to be a Query",
            )

        # The caller may supply per-request budgets; this agent instance is
        # shared across queries, so nothing here writes back to self.config.
        cfg = payload.get("config")
        if not isinstance(cfg, DeepResearchRuntimeConfig):
            cfg = self.config

        # A grounded planner has already seen a sample of the corpus, so its plan is
        # better information than this loop's blind first guess. When one is supplied
        # the early hops execute it; later hops fall back to planning for themselves.
        seed_plan = payload.get("seed_plan")
        if not isinstance(seed_plan, RetrievalPlan):
            seed_plan = None
        if seed_plan is not None:
            cfg = budget_for(seed_plan, cfg)
        pending_waves = hop_waves(seed_plan.steps) if seed_plan is not None else []
        reflect_between_hops = reflection_enabled(seed_plan)
        # Only a deep plan is open-ended enough to justify the loop reasoning past
        # what was planned; the bounded approaches stop when their steps are done.
        keep_planning_after_seed = (
            seed_plan is not None and seed_plan.approach is PlanApproach.DEEP
        )

        started = time.perf_counter()
        report = DeepResearchReport(
            engaged=True,
            trigger_reason=payload.get("trigger_reason"),
        )

        evidence: dict[str, Chunk] = {}
        self._merge_chunks(evidence, payload.get("seed_chunks") or [], cfg.max_evidence_chunks)

        asked: list[str] = []
        known_facts: list[str] = []
        gaps: list[str] = []
        stagnant_hops = 0
        stop_reason = "max_depth_reached"

        self.logger.info(
            "deep_research_started",
            query_id=query.id,
            trigger_reason=report.trigger_reason,
            seed_chunks=len(evidence),
            max_depth=cfg.max_depth,
            max_total_hops=cfg.max_total_hops,
        )
        # Recorded before the loop runs, both so the plan is visible even if the run
        # then fails, and because `pending_waves` is consumed by the loop.
        self._record_plan(
            context,
            query=query,
            cfg=cfg,
            report=report,
            seed_plan=seed_plan,
            waves=pending_waves,
            seed_chunks=len(evidence),
        )

        for depth in range(1, cfg.max_depth + 1):
            report.depth_reached = depth

            if self._out_of_time(started, cfg.time_budget_s):
                stop_reason = "time_budget_exhausted"
                break

            # ---- Where this hop's work comes from ---------------------------
            wave_table_steps: list[Any] = []
            if pending_waves:
                wave = pending_waves.pop(0)
                wave_table_steps = table_steps_for(wave)
                sub_questions = self._select_sub_questions(
                    sub_questions_for(wave), asked, cfg, report
                )
                # A wave of nothing but table steps is legitimate — the whole answer
                # may be one computation — so an empty sub-question list only stops
                # the loop when there is no table work either.
                if not sub_questions and not wave_table_steps:
                    stop_reason = "planner_repeated_sub_questions"
                    break
            elif seed_plan is not None and not keep_planning_after_seed:
                # The plan is the plan. A planner that saw the corpus decided what
                # this question needs; once its steps are done, spending another
                # call to ask a blind planner whether to continue would undo the
                # budget the approach was chosen for.
                stop_reason = "seed_plan_completed"
                break
            else:
                plan = await self._plan_hop(
                    query, evidence, known_facts, gaps, asked, depth, cfg, context
                )
                if plan.sufficient:
                    stop_reason = "planner_reported_sufficient"
                    break
                if not plan.sub_questions:
                    stop_reason = "planner_proposed_no_sub_questions"
                    break

                sub_questions = self._select_sub_questions(
                    plan.sub_questions, asked, cfg, report
                )
                if not sub_questions:
                    stop_reason = (
                        "hop_budget_exhausted"
                        if report.hops_used >= cfg.max_total_hops
                        else "planner_repeated_sub_questions"
                    )
                    break

            new_chunk_count = 0
            if sub_questions:
                new_chunk_count = await self._run_hop(
                    query=query,
                    sub_questions=sub_questions,
                    depth=depth,
                    context=context,
                    evidence=evidence,
                    report=report,
                    retrieval_strategy=str(payload.get("retrieval_strategy") or "hybrid"),
                    cfg=cfg,
                )
                asked.extend(sq.question for sq in sub_questions)

            # Table work runs after retrieval in the same hop: the table agent finds
            # its target among the accumulated chunks, so it needs this hop's
            # passages already merged in.
            new_chunk_count += await self._run_table_steps(
                steps=wave_table_steps,
                query=query,
                depth=depth,
                context=context,
                evidence=evidence,
                report=report,
                cfg=cfg,
                table_catalog=payload.get("table_catalog") or [],
            )

            stagnant_hops = stagnant_hops + 1 if new_chunk_count == 0 else 0
            if stagnant_hops >= cfg.stagnation_hops:
                stop_reason = "no_new_evidence"
                break

            if reflect_between_hops:
                reflection = await self._reflect(query, evidence, cfg)
                known_facts = reflection.known_facts or known_facts
                gaps = reflection.remaining_gaps or gaps
                if reflection.sufficient:
                    stop_reason = "evidence_sufficient"
                    break

            if report.hops_used >= cfg.max_total_hops:
                stop_reason = "hop_budget_exhausted"
                break
            if self._out_of_time(started, cfg.time_budget_s):
                stop_reason = "time_budget_exhausted"
                break

        report.stopped_because = stop_reason
        report.known_facts = known_facts
        report.remaining_gaps = gaps
        report.evidence_chunks = len(evidence)

        generation_result = await self._synthesize(
            query=query,
            evidence=list(evidence.values()),
            known_facts=known_facts,
            response_style=payload.get("response_style"),
            context=context,
            report=report,
            cfg=cfg,
        )

        report.duration_ms = int((time.perf_counter() - started) * 1000)
        generation_result.metadata["deep_research"] = report.to_dict()
        self._record_outcome(context, report)

        self.logger.info(
            "deep_research_completed",
            query_id=query.id,
            depth_reached=report.depth_reached,
            hops_used=report.hops_used,
            stopped_because=stop_reason,
            evidence_chunks=report.evidence_chunks,
            duration_ms=report.duration_ms,
        )

        return AgentResult(
            success=True,
            data=generation_result,
            metadata={"deep_research": report.to_dict()},
        )

    # ------------------------------------------------------------------
    # Loop stages
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Execution Inspector detail for the escalation row
    # ------------------------------------------------------------------

    def _record_plan(
        self,
        context: ExecutionContext | None,
        *,
        query: Query,
        cfg: DeepResearchRuntimeConfig,
        report: DeepResearchReport,
        seed_plan: RetrievalPlan | None,
        waves: list[Any],
        seed_chunks: int,
    ) -> None:
        """Publish what this run intends to do, before it does it.

        The escalation row previously recorded nothing, so opening it showed only
        the one-line summary from its step event. What a reader wants is the plan:
        the budget it is working to, and — when a grounded planner supplied one —
        the steps it will execute and why.
        """
        wave_of = {
            step.id: index + 1
            for index, wave in enumerate(waves or [])
            for step in wave
        }

        sections: list[Any] = [
            kv_section(
                "Run",
                {
                    "Question": query.text,
                    "Engaged because": _humanize(report.trigger_reason),
                    "Approach": _enum_text(seed_plan.approach) if seed_plan else "unplanned",
                    "Seed passages": seed_chunks,
                    "Max depth": cfg.max_depth,
                    "Max hops": cfg.max_total_hops,
                    "Breadth per hop": cfg.breadth,
                    "Time budget": f"{cfg.time_budget_s} s",
                },
            )
        ]

        if seed_plan is not None and seed_plan.steps:
            sections.append(
                table_section(
                    "Plan",
                    ["Wave", "Step", "Kind", "What to find", "Why", "Depends on"],
                    [
                        [
                            wave_of.get(step.id, ""),
                            step.id,
                            _enum_text(step.kind),
                            step.table_intent or step.question,
                            step.reason,
                            ", ".join(step.depends_on),
                        ]
                        for step in seed_plan.steps
                    ],
                )
            )
            sections.append(text_section("Planner reasoning", seed_plan.reasoning))
            sections.append(text_section("Answer contract", seed_plan.answer_contract))
            if seed_plan.stop_conditions:
                sections.append(
                    text_section("Stop conditions", "\n".join(seed_plan.stop_conditions))
                )
        else:
            sections.append(
                text_section(
                    "Plan",
                    "No plan was supplied by the query planner — this run decides what "
                    "to look up one hop at a time. Each hop's decision is recorded below.",
                )
            )

        record_step_detail(
            context,
            step_id=_ENGAGED_STEP_ID,
            agent_name=self.name,
            label="Deep research engaged",
            sections=sections,
        )

    def _record_hop_plan(
        self,
        context: ExecutionContext | None,
        *,
        depth: int,
        plan: DeepPlan,
        prompt: str,
    ) -> None:
        """Publish one self-planning decision.

        Only reached when there is no seed plan step to execute, so these sections
        are the plan for that hop. The proposed questions are recorded before
        de-duplication, which is what makes a "planner repeated sub-questions" stop
        legible rather than mysterious.
        """
        lines = []
        if plan.reasoning:
            lines.append(plan.reasoning)
        if plan.sufficient:
            lines.append("Judged the gathered evidence sufficient — stopping here.")
        for index, sub_question in enumerate(plan.sub_questions, start=1):
            lines.append(
                f"{index}. {sub_question.question}"
                + (f"\n   why: {sub_question.reason}" if sub_question.reason else "")
            )
        if not lines:
            lines.append("The planner proposed nothing.")

        sections: list[Any] = [text_section(f"Hop {depth} — planned", "\n".join(lines))]
        # Only the first hop's prompt: they share a template and differ only by the
        # evidence gathered so far, so repeating it per hop is bulk without insight.
        if depth == 1:
            sections.append(text_section("Planning prompt (hop 1)", prompt))

        record_step_detail(
            context,
            step_id=_ENGAGED_STEP_ID,
            agent_name=self.name,
            sections=sections,
        )

    def _record_outcome(
        self,
        context: ExecutionContext | None,
        report: DeepResearchReport,
    ) -> None:
        """Publish what the run actually did, against the plan recorded above."""
        record_step_detail(
            context,
            step_id=_ENGAGED_STEP_ID,
            agent_name=self.name,
            sections=[
                kv_section(
                    "Outcome",
                    {
                        "Depth reached": report.depth_reached,
                        "Hops used": report.hops_used,
                        "Evidence gathered": report.evidence_chunks,
                        "Stopped because": _humanize(report.stopped_because),
                        "Duration": f"{report.duration_ms} ms",
                    },
                ),
                table_section(
                    "Sub-questions researched",
                    ["Hop", "Sub-question", "Why", "Found", "New", "Outcome"],
                    [
                        [
                            hop.depth,
                            hop.question,
                            hop.reason,
                            hop.chunks_found,
                            hop.new_chunks,
                            hop.error or f"{hop.duration_ms} ms",
                        ]
                        for hop in report.sub_questions
                    ],
                    empty_note="No sub-questions were researched.",
                ),
                text_section(
                    "Known facts",
                    "\n".join(f"- {fact}" for fact in report.known_facts),
                ),
                text_section(
                    "Still missing",
                    "\n".join(f"- {gap}" for gap in report.remaining_gaps),
                ),
            ],
        )

    async def _plan_hop(
        self,
        query: Query,
        evidence: dict[str, Chunk],
        known_facts: Sequence[str],
        gaps: Sequence[str],
        asked: Sequence[str],
        depth: int,
        cfg: DeepResearchRuntimeConfig,
        context: ExecutionContext | None = None,
    ) -> DeepPlan:
        """Ask the LLM what to retrieve next.

        A planning failure is not fatal: an empty plan simply ends the loop and
        the run falls through to synthesis with whatever was gathered.
        """
        prompt = DEEP_PLAN_PROMPT.format(
            query=query.text,
            evidence=self._evidence_block(list(evidence.values()), cfg),
            known_facts=self._bullets(known_facts),
            gaps=self._bullets(gaps),
            asked=self._bullets(asked),
            breadth=cfg.breadth,
        )
        try:
            plan = await self.llm.complete_structured(
                prompt,
                DeepPlan,
                system_prompt=DEEP_PLAN_SYSTEM_PROMPT,
            )
        except Exception as exc:
            self.logger.warning("deep_research_plan_failed", depth=depth, error=str(exc))
            return DeepPlan(sufficient=False, sub_questions=[])

        assert isinstance(plan, DeepPlan)
        self.logger.info(
            "deep_research_hop_planned",
            depth=depth,
            sufficient=plan.sufficient,
            num_sub_questions=len(plan.sub_questions),
        )
        self._record_hop_plan(context, depth=depth, plan=plan, prompt=prompt)
        return plan

    async def _run_hop(
        self,
        *,
        query: Query,
        sub_questions: Sequence[SubQuestion],
        depth: int,
        context: ExecutionContext,
        evidence: dict[str, Chunk],
        report: DeepResearchReport,
        retrieval_strategy: str,
        cfg: DeepResearchRuntimeConfig,
    ) -> int:
        """Retrieve for each sub-question in parallel and merge new evidence.

        Returns:
            Number of chunks added to ``evidence`` that were not already present.
        """
        step_ids = [f"deep-{depth}-{index}" for index in range(len(sub_questions))]

        for sub_question, step_id in zip(sub_questions, step_ids, strict=True):
            await emit_step_event(
                context,
                {
                    "type": "step_start",
                    "agent_name": "DeepResearchAgent",
                    "step_id": step_id,
                    "label": f"Hop {depth} · {sub_question.question}",
                    "detail": sub_question.reason or "Looking up a supporting fact.",
                    "depth": depth,
                },
            )

        results = await asyncio.gather(
            *(
                self._retrieve_sub_question(
                    query=query,
                    sub_question=sub_question,
                    context=context,
                    retrieval_strategy=retrieval_strategy,
                    cfg=cfg,
                )
                for sub_question in sub_questions
            ),
            return_exceptions=True,
        )

        new_total = 0
        for sub_question, step_id, outcome in zip(sub_questions, step_ids, results, strict=True):
            hop = HopRecord(question=sub_question.question, reason=sub_question.reason, depth=depth)

            hop_chunks: list[Any] = []
            if isinstance(outcome, BaseException):
                hop.error = str(outcome)
                self.logger.warning(
                    "deep_research_hop_failed",
                    depth=depth,
                    question=sub_question.question,
                    error=str(outcome),
                )
            else:
                chunks, hop.duration_ms = outcome
                hop_chunks = list(chunks)
                hop.chunks_found = len(chunks)
                hop.new_chunks = self._merge_chunks(evidence, chunks, cfg.max_evidence_chunks)
                new_total += hop.new_chunks

            record_step_detail(
                context,
                step_id=step_id,
                agent_name="DeepResearchAgent",
                label=f"Hop {depth} · {sub_question.question}",
                sections=[
                    kv_section(
                        "Hop",
                        {
                            "Depth": depth,
                            "Chunks found": hop.chunks_found,
                            "New chunks": hop.new_chunks,
                            "Duration": f"{hop.duration_ms} ms" if hop.duration_ms else None,
                        },
                    ),
                    text_section("Sub-question", sub_question.question),
                    text_section("Why it was asked", sub_question.reason),
                    text_section("Error", hop.error),
                    chunks_section("Passages retrieved", hop_chunks),
                ],
            )

            report.hops_used += 1
            report.sub_questions.append(hop)

            await emit_step_event(
                context,
                {
                    "type": "step_complete",
                    "agent_name": "DeepResearchAgent",
                    "step_id": step_id,
                    "label": f"Hop {depth} · {sub_question.question}",
                    "detail": self._hop_detail(hop),
                    "depth": depth,
                    "success": hop.error is None,
                    "duration_ms": hop.duration_ms,
                    **({"error": hop.error} if hop.error else {}),
                },
            )

        return new_total

    async def _run_table_steps(
        self,
        *,
        steps: Sequence[Any],
        query: Query,
        depth: int,
        context: ExecutionContext,
        evidence: dict[str, Chunk],
        report: DeepResearchReport,
        cfg: DeepResearchRuntimeConfig,
        table_catalog: Sequence[Any] = (),
    ) -> int:
        """Answer a wave's table steps with SQL and fold the results into evidence.

        Retrieval finds text and cannot compute; a total, a maximum or a lookup in a
        table too large to read is arithmetic over a column. Running this inside the
        loop — rather than once, before it, as the linear pipeline does — is what
        lets a later hop ask a question whose answer depends on a computed value.

        Failures are absorbed. A table step that produces no rows leaves the
        retrieved text in place, exactly as the standalone table agent does.

        Returns:
            Number of computed-result chunks added to ``evidence``.
        """
        if not steps:
            return 0

        if self.table_query_agent is None:
            self.logger.info("deep_research_table_step_skipped", reason="no_table_agent")
            return 0

        added = 0
        for index, step in enumerate(steps):
            question = step.table_intent or step.question
            hop = HopRecord(question=question, reason=step.reason, depth=depth)
            started = time.perf_counter()

            try:
                # The catalog rides under its own key rather than being folded into
                # the evidence. The agent queries every table present in `context`,
                # so merging thirty catalogued schemas in would fire thirty SQL
                # generations; here the catalog is consulted only to resolve a
                # planned table retrieval never surfaced.
                result = await self.table_query_agent.execute(
                    AgentInput(
                        data={
                            "query": question,
                            "context": list(evidence.values()),
                            "catalog": list(table_catalog),
                            # Without this the agent re-derives the top-ranked table
                            # and the planner's choice — made against the corpus
                            # digest — is silently discarded.
                            "table_id": step.table_id,
                        }
                    ),
                    context,
                )
                returned = result.data if isinstance(result.data, list) else []
                # The agent returns the whole chunk list with any computed result
                # prepended, so only genuinely new chunks count as progress.
                hop.chunks_found = len(returned)
                hop.new_chunks = self._merge_chunks(
                    evidence, returned, cfg.max_evidence_chunks
                )
                added += hop.new_chunks
            except Exception as exc:  # noqa: BLE001 - degrade to the retrieved text
                hop.error = str(exc)
                self.logger.warning(
                    "deep_research_table_step_failed",
                    depth=depth,
                    table_id=step.table_id,
                    error=str(exc)[:300],
                )

            hop.duration_ms = int((time.perf_counter() - started) * 1000)
            report.hops_used += 1
            report.sub_questions.append(hop)

            await emit_step_event(
                context,
                {
                    "type": "step_complete",
                    "agent_name": "DeepResearchAgent",
                    "step_id": f"deep-{depth}-table-{index}",
                    "label": f"Hop {depth} · table query",
                    "detail": (
                        f"Computed from {step.table_id}."
                        if hop.error is None
                        else "Falling back to the retrieved text."
                    ),
                    "depth": depth,
                    "success": hop.error is None,
                    "duration_ms": hop.duration_ms,
                    **({"error": hop.error} if hop.error else {}),
                },
            )

        return added

    async def _retrieve_sub_question(
        self,
        *,
        query: Query,
        sub_question: SubQuestion,
        context: ExecutionContext,
        retrieval_strategy: str,
        cfg: DeepResearchRuntimeConfig,
    ) -> tuple[list[Chunk], int]:
        """Retrieve and rerank for one sub-question.

        The sub-query inherits the original query's metadata so corpus and
        document scoping stay in force across every hop.
        """
        started = time.perf_counter()
        sub_query = Query(
            id=str(uuid.uuid4()),
            text=sub_question.question,
            parameters=dict(query.parameters or {}),
            metadata=dict(query.metadata or {}),
        )

        params = RetrievalAgent.build_parameters(
            sub_query,
            strategy=retrieval_strategy,
            top_k=cfg.sub_question_top_k,
        )
        result = await self.retrieval_agent.execute(
            AgentInput(data=sub_query, parameters=params),
            context,
        )
        if not result.success or not isinstance(result.data, RetrievalResult):
            raise RuntimeError(result.error or "retrieval returned no result")

        retrieval_result: RetrievalResult = result.data
        if retrieval_result.chunks:
            retrieval_result = await self._rerank(retrieval_result, context, cfg)

        duration_ms = int((time.perf_counter() - started) * 1000)
        return list(retrieval_result.chunks), duration_ms

    async def _rerank(
        self,
        retrieval_result: RetrievalResult,
        context: ExecutionContext,
        cfg: DeepResearchRuntimeConfig,
    ) -> RetrievalResult:
        """Rerank a sub-question's pool, degrading to the raw order on failure."""
        try:
            return await self.reranking_agent.rerank(
                retrieval_result,
                strategy=cfg.rerank_strategy,
                context=context,
            )
        except Exception as exc:
            self.logger.warning("deep_research_rerank_failed", error=str(exc))
            return retrieval_result

    async def _reflect(
        self,
        query: Query,
        evidence: dict[str, Chunk],
        cfg: DeepResearchRuntimeConfig,
    ) -> DeepReflection:
        """Ask the LLM what is now known and what is still missing."""
        prompt = DEEP_REFLECT_PROMPT.format(
            query=query.text,
            evidence=self._evidence_block(list(evidence.values()), cfg),
        )
        try:
            reflection = await self.llm.complete_structured(
                prompt,
                DeepReflection,
                system_prompt=DEEP_REFLECT_SYSTEM_PROMPT,
            )
        except Exception as exc:
            self.logger.warning("deep_research_reflection_failed", error=str(exc))
            return DeepReflection(sufficient=False)

        assert isinstance(reflection, DeepReflection)
        self.logger.info(
            "deep_research_reflected",
            sufficient=reflection.sufficient,
            num_known_facts=len(reflection.known_facts),
            num_gaps=len(reflection.remaining_gaps),
        )
        return reflection

    async def _synthesize(
        self,
        *,
        query: Query,
        evidence: list[Chunk],
        known_facts: Sequence[str],
        response_style: Any,
        context: ExecutionContext,
        report: DeepResearchReport,
        cfg: DeepResearchRuntimeConfig,
    ) -> GenerationResult:
        """Derive the final answer from the accumulated evidence."""
        step_id = "deep-synthesis"
        await emit_step_event(
            context,
            {
                "type": "step_start",
                "agent_name": "DeepResearchAgent",
                "step_id": step_id,
                "label": "Deep synthesis",
                "detail": f"Deriving an answer from {len(evidence)} gathered passages.",
            },
        )
        started = time.perf_counter()

        if not evidence:
            result = self._no_evidence_result()
            await emit_step_event(
                context,
                {
                    "type": "step_complete",
                    "agent_name": "DeepResearchAgent",
                    "step_id": step_id,
                    "label": "Deep synthesis",
                    "detail": "No evidence could be gathered.",
                    "success": True,
                    "duration_ms": int((time.perf_counter() - started) * 1000),
                },
            )
            return result

        evidence_block = self._fmt._build_context_block(evidence, cfg.max_context_chars)
        prompt = DEEP_SYNTHESIS_PROMPT.format(
            query=query.text,
            evidence=evidence_block,
            known_facts=self._bullets(known_facts),
            style_instruction=self._fmt._response_style_instruction(response_style),
            symbol_instruction=render_symbol_instruction(),
        )
        record_step_detail(
            context,
            step_id=step_id,
            agent_name="DeepResearchAgent",
            label="Deep synthesis",
            sections=[
                kv_section(
                    "Synthesis",
                    {
                        "Evidence passages": len(evidence),
                        "Context budget": cfg.max_context_chars,
                        "Evidence characters sent": len(evidence_block or ""),
                        "Known facts": len(known_facts or []),
                    },
                ),
                text_section("System prompt", DEEP_SYNTHESIS_SYSTEM_PROMPT),
                text_section("Synthesis prompt", prompt),
            ],
        )

        error: str | None = None
        try:
            synthesis = await self.llm.complete_structured(
                prompt,
                DeepSynthesis,
                system_prompt=DEEP_SYNTHESIS_SYSTEM_PROMPT,
            )
            assert isinstance(synthesis, DeepSynthesis)
            result = self._build_generation_result(synthesis, evidence)
            # The derivation quotes its inputs, so it echoes chunk ids just as the
            # answer does. Without the same finalisation the working is rendered as
            # raw UUIDs, which no reader can check against the source.
            computed, _ = self._compute_derivation(synthesis)
            report.derivation = self._finalize_derivation(computed, evidence)
            record_step_detail(
                context,
                step_id=step_id,
                sections=[
                    text_section("Answer", result.text),
                    text_section("Derivation", report.derivation),
                ],
            )
        except Exception as exc:
            error = str(exc)
            self.logger.error("deep_research_synthesis_failed", error=error)
            result = self._no_evidence_result(
                text=(
                    "I gathered supporting material but could not complete the analysis "
                    "needed to answer that."
                )
            )

        await emit_step_event(
            context,
            {
                "type": "step_complete",
                "agent_name": "DeepResearchAgent",
                "step_id": step_id,
                "label": "Deep synthesis",
                "detail": "Answer derived from the gathered evidence.",
                "success": error is None,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                **({"error": error} if error else {}),
            },
        )
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _apply_computed_result(self, answer: str, report: dict[str, Any]) -> str:
        """Substitute the computed figure into the answer sentence.

        The prompt asks for ``<<RESULT>>`` where the number belongs, because the model
        must not compute it. Two failure modes are handled explicitly, since both
        reached users:

        - The placeholder is left unsubstituted, so the answer reads "… is <<RESULT>>".
        - The model writes a word like "computation" instead of the token, so the
          answer reads "… is computation" with the real figure nowhere in sight.

        The first is fixed by substituting; the second by appending the figure, since
        arbitrary prose cannot be reliably repaired but the number must still appear.
        """
        text = answer or ""
        result = report.get("result")

        if report.get("computed") and result:
            if _RESULT_TOKEN_RE.search(text):
                return _RESULT_TOKEN_RE.sub(lambda _m: str(result), text)
            # Observed failure: the model names the schema field instead of using the
            # token, yielding "the total … is computation". Where a value follows a
            # copula, that word is standing in for the figure, so substitute it.
            if _FIELD_NAME_AS_PLACEHOLDER_RE.search(text):
                self.logger.info("computed_result_replaced_field_name", result=result)
                return _FIELD_NAME_AS_PLACEHOLDER_RE.sub(
                    lambda m: f"{m.group(1)} {result}", text
                )
            self.logger.info("computed_result_appended_no_placeholder", result=result)
            body = text.strip().rstrip(".")
            return f"{body}. Computed total: {result}." if body else str(result)

        # No usable result: a bare token must never surface to the reader.
        if _RESULT_TOKEN_RE.search(text):
            return _RESULT_TOKEN_RE.sub("a figure that could not be computed", text)
        return text

    def _compute_derivation(
        self, synthesis: DeepSynthesis
    ) -> tuple[str | None, dict[str, Any]]:
        """Perform the computation the model proposed, and report what happened.

        The model states which figures to combine and how; the arithmetic is done
        here. That is the whole point of the split — models read documents well and
        add badly, so the answer's numbers come from Python.

        Returns ``(derivation_text, report)``. ``derivation_text`` falls back to the
        model's own prose when no computation was proposed, so an answer never fails
        merely because the working could not be structured.
        """
        report: dict[str, Any] = {"computed": False}
        computation = getattr(synthesis, "computation", None)
        if computation is None or not computation.operands:
            return synthesis.derivation, report

        quantities = []
        unparsed: list[str] = []
        for operand in computation.operands:
            quantity = parse_quantity(
                operand.value,
                default_unit=(operand.unit or ""),
                default_currency=operand.currency,
            )
            if quantity is None:
                unparsed.append(operand.value)
            else:
                quantities.append(quantity)

        if unparsed:
            # Refuse rather than compute on a partial set: a total missing one input
            # is worse than an admission that it could not be computed.
            report.update(error=f"could not read {', '.join(repr(u) for u in unparsed)}")
            self.logger.warning("derivation_operand_unparsed", values=unparsed)
            return synthesis.derivation, report

        evaluation = evaluate(computation.operation, quantities)
        report.update(
            operation=evaluation.operation,
            inputs=evaluation.inputs,
            computed=evaluation.ok,
        )
        if not evaluation.ok:
            report["error"] = evaluation.error
            self.logger.warning(
                "derivation_not_computable",
                operation=computation.operation,
                error=evaluation.error,
            )
            return synthesis.derivation, report

        report["result"] = evaluation.rendered()
        lines = []
        if computation.explanation:
            lines.append(computation.explanation.strip())
        for operand in computation.operands:
            cite = f" [{operand.source_chunk_id}]" if operand.source_chunk_id else ""
            lines.append(f"- {operand.value}{cite}")
        lines.append(f"= {evaluation.rendered()}  ({evaluation.working})")
        return "\n".join(lines), report

    def _finalize_derivation(
        self,
        derivation: str | None,
        evidence: list[Chunk],
    ) -> str | None:
        """Rewrite chunk ids in the derivation into checkable source locators.

        The derivation is shown to the user as the working behind a derived value, so
        it is held to the same standard as the answer: every reference names a
        document and a page or line rather than an opaque id.
        """
        if not derivation:
            return derivation
        return self._fmt._finalize_answer_text(derivation, chunks=evidence)

    def _build_generation_result(
        self,
        synthesis: DeepSynthesis,
        evidence: list[Chunk],
    ) -> GenerationResult:
        """Shape the deep answer exactly like the normal generation path."""
        source_chunk_ids = self._fmt._resolve_source_chunk_ids(synthesis.source_chunks, evidence)
        # Compute first: the answer sentence carries a placeholder for the figure.
        computed, computation_report = self._compute_derivation(synthesis)
        answer_text = self._fmt._finalize_answer_text(
            self._apply_computed_result(synthesis.answer, computation_report),
            chunks=evidence,
        )
        derivation = self._finalize_derivation(computed, evidence)
        return GenerationResult(
            text=answer_text,
            citations=source_chunk_ids,
            metadata={
                "strategy": "deep_research",
                "model": self._llm_config.model,
                "temperature": self._llm_config.temperature,
                "grounded": True,
                "num_chunks": len(evidence),
                "confidence": synthesis.confidence,
                "missing_information": synthesis.missing_information,
                "derivation": derivation,
                "computation": computation_report,
                "citations": self._fmt._build_citations(evidence, source_chunk_ids),
            },
        )

    def _no_evidence_result(self, text: str | None = None) -> GenerationResult:
        """Fallback result when nothing could be gathered or synthesized."""
        return GenerationResult(
            text=text or "I don't have enough information in the retrieved context to answer that.",
            citations=[],
            metadata={
                "strategy": "deep_research",
                "model": self._llm_config.model,
                "temperature": self._llm_config.temperature,
                "grounded": True,
                "reason": "no_context",
                "num_chunks": 0,
                "confidence": "low",
                "missing_information": True,
                "citations": [],
            },
        )

    def _select_sub_questions(
        self,
        proposed: Sequence[SubQuestion],
        asked: Sequence[str],
        cfg: DeepResearchRuntimeConfig,
        report: DeepResearchReport,
    ) -> list[SubQuestion]:
        """Drop repeats and trim to what the breadth and hop budget allow."""
        seen = {question.strip().lower() for question in asked}
        remaining_budget = max(0, cfg.max_total_hops - report.hops_used)

        selected: list[SubQuestion] = []
        for candidate in proposed:
            question = candidate.question.strip()
            if not question or question.lower() in seen:
                continue
            seen.add(question.lower())
            selected.append(candidate)
            if len(selected) >= min(cfg.breadth, remaining_budget):
                break
        return selected

    @staticmethod
    def _merge_chunks(
        evidence: dict[str, Chunk],
        chunks: Sequence[Any],
        cap: int,
    ) -> int:
        """Merge chunks into the evidence pool, deduped by id and capped.

        Returns:
            How many chunks were newly added.
        """
        added = 0
        for chunk in chunks:
            if not isinstance(chunk, Chunk) or not chunk.id:
                continue
            if chunk.id in evidence:
                continue
            if len(evidence) >= cap:
                break
            evidence[chunk.id] = chunk
            added += 1
        return added

    def _evidence_block(self, chunks: list[Chunk], cfg: DeepResearchRuntimeConfig) -> str:
        """Render the evidence pool for the planning and reflection prompts."""
        if not chunks:
            return _NONE_YET
        return self._fmt._build_context_block(chunks, cfg.max_reasoning_context_chars)

    @staticmethod
    def _bullets(items: Sequence[str]) -> str:
        """Render a list as prompt bullets, or a placeholder when empty."""
        cleaned = [str(item).strip() for item in items if str(item).strip()]
        if not cleaned:
            return _NONE_YET
        return "\n".join(f"- {item}" for item in cleaned)

    @staticmethod
    def _hop_detail(hop: HopRecord) -> str:
        """Human-readable outcome of a hop, shown under the step in the UI."""
        if hop.error:
            return f"Lookup failed: {hop.error}"
        if hop.chunks_found == 0:
            return "No matching passages found."
        if hop.new_chunks == 0:
            return f"{hop.chunks_found} passages, all already seen."
        return f"{hop.new_chunks} new passages (of {hop.chunks_found})."

    @staticmethod
    def _out_of_time(started: float, budget_s: float) -> bool:
        """Whether the wall-clock budget for the run has been spent."""
        return (time.perf_counter() - started) >= budget_s
