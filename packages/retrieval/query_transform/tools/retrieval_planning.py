"""RetrievalPlanningTool — decide how to answer, having first seen the corpus.

Every other tool in this package reasons about the *wording* of a question. This one
reasons about whether the corpus can answer it: it is handed a digest of a probe
retrieval pass and produces an executable plan — which lookups, in what order, over
which table, and whether the result deserves to be shown as something other than a
paragraph.

Two invariants make the plan safe to execute:

* A ``table_id`` must name a table the planner was actually shown. A model asked to
  plan SQL will otherwise invent a plausible-looking table, and the step would reach
  the SQL prompt as a schema-less instruction to query something that does not exist.
* The plan states what to *find*. Any step is free to say "retrieve the FY25 total";
  none may state what that total is.

Failure is never fatal. An unparseable response, an empty plan, or a missing digest
all leave ``state.retrieval_plan`` as a single-pass plan, which is precisely the
behaviour of the pipeline before this tool existed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import structlog
from pydantic import BaseModel, Field

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    PlanApproach,
    PlanStepKind,
    PresentationIntent,
    PresentationLayout,
    QueryTransformState,
    RetrievalPlan,
    RetrievalPlanStep,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool

logger = structlog.get_logger(__name__)


class _PlanResponse(BaseModel):
    """The raw LLM response, before validation against the digest.

    Deliberately permissive — a model that returns a slightly wrong shape should
    lose the fields it got wrong, not the whole plan.
    """

    approach: str = "single_pass"
    reasoning: str = ""
    answer_contract: str = ""
    max_hops: int = 1
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    presentation: Dict[str, Any] = Field(default_factory=dict)


def _single_pass_plan(query: str, reason: str) -> RetrievalPlan:
    """The plan that reproduces the pipeline's behaviour without a planner."""
    return RetrievalPlan(
        approach=PlanApproach.SINGLE_PASS,
        steps=[RetrievalPlanStep(id="s1", kind=PlanStepKind.RETRIEVE, question=query)],
        max_hops=1,
        reasoning=reason,
    )


def _coerce_enum(enum_cls, value: Any, default):
    """Map a model's string onto an enum member, falling back rather than raising."""
    try:
        return enum_cls(str(value).strip().lower())
    except (ValueError, AttributeError):
        return default


class RetrievalPlanningTool(BaseTool):
    """Turns a question plus a corpus digest into an executable retrieval plan."""

    name = "retrieval_planning"
    description = (
        "Plans retrieval against the actual corpus: sub-questions, table queries, "
        "hop budget, and whether the answer warrants a visual presentation."
    )

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        max_steps: int = 6,
        domain_context: str | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._max_steps = max_steps
        self._domain_context = domain_context

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        max_steps = int(config.model_extra.get("max_steps", self._max_steps))
        digest_block, known_table_ids = self._digest_from_state(state)

        # No probe ran, or it found nothing. Planning from the query text alone is
        # what the rest of this package already does, and doing it again here would
        # only add a call and a chance to be wrong.
        if not digest_block:
            state.retrieval_plan = _single_pass_plan(
                state.working_query, "No corpus evidence was available to plan against."
            )
            return ToolResult(
                tool_name=self.name,
                success=True,
                metadata={"planned": False, "reason": "no_evidence_digest"},
            )

        template = self._prompts.get("retrieval_planning")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "conversation_history": state.conversation_history,
                "evidence_digest": digest_block,
                "max_steps": max_steps,
            },
            domain_context=self._domain_context,
        )

        try:
            parsed: _PlanResponse = await self._llm.complete_structured(
                prompt=prompt,
                output_schema=_PlanResponse,
            )
        except Exception as exc:  # noqa: BLE001 - degrade, never fail the query
            logger.warning("retrieval_planning_failed", error=str(exc)[:300])
            state.retrieval_plan = _single_pass_plan(
                state.working_query, "Planning call failed; falling back to one pass."
            )
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(exc)[:300],
                metadata={"planned": False, "reason": "llm_error"},
            )

        plan, demoted = self._build_plan(parsed, state.working_query, known_table_ids, max_steps)
        state.retrieval_plan = plan

        state.record_transformation(
            tool_name=self.name,
            description=f"Planned {plan.approach.value} retrieval in {len(plan.steps)} step(s)",
            before=state.working_query,
            after=plan.answer_contract or plan.reasoning,
            extra={
                "approach": plan.approach.value,
                "steps": [step.question for step in plan.steps],
                "table_ids": [s.table_id for s in plan.table_steps()],
                "presentation": plan.presentation.layout.value,
                "demoted_table_steps": demoted,
            },
        )
        state.add_reasoning(
            f"Planned {plan.approach.value} retrieval over {len(plan.steps)} step(s)."
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "planned": True,
                "approach": plan.approach.value,
                "num_steps": len(plan.steps),
                "num_table_steps": len(plan.table_steps()),
                "demoted_table_steps": demoted,
                "presentation_eligible": plan.presentation.eligible,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _digest_from_state(state: QueryTransformState) -> tuple[str, set[str]]:
        """Render the digest for the prompt and collect the table ids it names.

        The digest arrives as a plain dict on ``retrieval_context`` — the orchestrator
        serialises it there so this package needs no dependency on retrieval types.
        """
        context = state.retrieval_context
        if not isinstance(context, dict):
            return "", set()

        # Rebuilding the dataclass keeps one renderer for the prompt block, so what
        # the inspector shows and what the model reads cannot drift apart.
        try:
            from packages.orchestration.evidence_digest import (
                ChunkPreview,
                EvidenceDigest,
                TableFacet,
            )

            digest = EvidenceDigest(
                chunk_previews=[
                    ChunkPreview(**preview) for preview in context.get("chunk_previews", [])
                ],
                tables=[
                    TableFacet(
                        table_id=table.get("table_id", ""),
                        caption=table.get("caption"),
                        schema=table.get("schema", ""),
                        row_count=table.get("row_count", 0),
                        page=table.get("page"),
                        column_types=[tuple(pair) for pair in table.get("column_types", [])],
                        columns=list(table.get("columns") or []),
                        notes=list(table.get("notes") or []),
                        retrieved=bool(table.get("retrieved", True)),
                    )
                    for table in context.get("tables", [])
                ],
                document_types=list(context.get("document_types", [])),
                metadata_facets=dict(context.get("metadata_facets", {})),
                probe_chunk_count=int(context.get("probe_chunk_count", 0)),
            )
        except (TypeError, ValueError) as exc:
            logger.warning("evidence_digest_unreadable", error=str(exc)[:200])
            return "", set()

        if digest.is_empty:
            return "", set()
        return digest.to_prompt_block(), set(digest.table_ids())

    def _build_plan(
        self,
        parsed: _PlanResponse,
        query: str,
        known_table_ids: set[str],
        max_steps: int,
    ) -> tuple[RetrievalPlan, int]:
        """Validate the model's plan into one that is safe to execute.

        Returns the plan and how many table steps were demoted to plain retrieval
        because they named a table that was never offered.
        """
        steps: List[RetrievalPlanStep] = []
        demoted = 0

        for index, raw in enumerate(parsed.steps[:max_steps]):
            if not isinstance(raw, dict):
                continue
            question = str(raw.get("question") or "").strip()
            if not question:
                continue

            kind = _coerce_enum(PlanStepKind, raw.get("kind"), PlanStepKind.RETRIEVE)
            table_id = raw.get("table_id")
            table_id = str(table_id).strip() if table_id else None

            # An invented table id is the one failure that must not reach execution:
            # the SQL prompt would be handed a table name with no schema behind it.
            if kind is PlanStepKind.TABLE_QUERY and (
                not table_id or table_id not in known_table_ids
            ):
                logger.warning(
                    "plan_step_demoted_unknown_table",
                    table_id=table_id,
                    known=sorted(known_table_ids),
                )
                kind = PlanStepKind.RETRIEVE
                table_id = None
                demoted += 1

            steps.append(
                RetrievalPlanStep(
                    id=str(raw.get("id") or f"s{index + 1}"),
                    kind=kind,
                    question=question,
                    reason=str(raw.get("reason") or ""),
                    depends_on=[str(d) for d in (raw.get("depends_on") or []) if d],
                    table_id=table_id,
                    table_intent=(
                        str(raw.get("table_intent")) if raw.get("table_intent") else None
                    ),
                    metadata_filters=(
                        dict(raw.get("metadata_filters"))
                        if isinstance(raw.get("metadata_filters"), dict)
                        else {}
                    ),
                )
            )

        steps = self._prune_dangling_dependencies(steps)

        if not steps:
            return (
                _single_pass_plan(query, "Planner proposed no usable steps."),
                demoted,
            )

        approach = _coerce_enum(PlanApproach, parsed.approach, PlanApproach.SINGLE_PASS)
        # A plan with only one step is a single pass whatever the model called it,
        # and letting it claim otherwise would buy a reflection round for nothing.
        if len(steps) == 1 and steps[0].kind is PlanStepKind.RETRIEVE:
            approach = PlanApproach.SINGLE_PASS

        return (
            RetrievalPlan(
                approach=approach,
                steps=steps,
                max_hops=max(1, min(int(parsed.max_hops or 1), 5)),
                answer_contract=str(parsed.answer_contract or ""),
                reasoning=str(parsed.reasoning or ""),
                presentation=self._build_presentation(parsed.presentation),
            ),
            demoted,
        )

    @staticmethod
    def _prune_dangling_dependencies(
        steps: List[RetrievalPlanStep],
    ) -> List[RetrievalPlanStep]:
        """Drop depends_on entries naming a step that is not in the plan.

        A dangling dependency would block its step forever in a dependency-wave
        executor. Dropping the edge degrades ordering; keeping it drops the step.
        """
        known = {step.id for step in steps}
        for step in steps:
            step.depends_on = [dep for dep in step.depends_on if dep in known and dep != step.id]
        return steps

    @staticmethod
    def _build_presentation(raw: Any) -> PresentationIntent:
        if not isinstance(raw, dict):
            return PresentationIntent()

        layout = _coerce_enum(
            PresentationLayout, raw.get("layout"), PresentationLayout.PROSE
        )
        eligible = bool(raw.get("eligible", False))
        # "eligible with a prose layout" is a contradiction the model produces often
        # enough to be worth resolving here rather than in every consumer.
        if layout is PresentationLayout.PROSE:
            eligible = False

        return PresentationIntent(
            eligible=eligible,
            layout=layout,
            requested_blocks=[str(b) for b in (raw.get("requested_blocks") or []) if b],
            rationale=str(raw.get("rationale") or ""),
        )
