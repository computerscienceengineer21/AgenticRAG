"""Turning a retrieval plan into hops the evidence loop can execute.

The deep research loop has always planned each hop for itself, from scratch, with no
idea what the corpus holds until it has already searched it. When a grounded planner
runs first — one that has seen a sample of the corpus, including which tables are
queryable — its plan is strictly better information than the loop's own first guess,
and hop one should simply execute it.

This module is the translation layer between the two. It holds no I/O and no LLM
calls, which is the point: the scheduling rules that decide *what runs when* are the
part worth testing on their own, separately from retrieval.

Three jobs:

* ``hop_waves`` — order plan steps so a step never runs before the step it depends
  on. This is what makes second- and third-degree querying expressible: "find the
  branch with the highest fee" then "find that branch's FY24 figure".
* ``sub_questions_for`` — present retrieval steps in the shape the existing hop
  machinery already consumes, so seeded hops and planned hops run through identical
  code.
* ``budget_for`` — map a plan's declared approach onto a hop budget, which is how
  deep mode becomes "the same loop, turned up" rather than a separate agent.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Sequence

import structlog

from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.deep_research.schemas import SubQuestion
from packages.retrieval.query_transform.schemas import (
    PlanApproach,
    PlanStepKind,
    RetrievalPlan,
    RetrievalPlanStep,
)

logger = structlog.get_logger(__name__)


def hop_waves(steps: Sequence[RetrievalPlanStep]) -> List[List[RetrievalPlanStep]]:
    """Group plan steps into waves that respect ``depends_on``.

    Steps within a wave are independent and can run together; each wave runs after
    the one before it. A step whose dependencies can never be satisfied — because
    they form a cycle — is emitted in a final wave rather than dropped: executing it
    with incomplete evidence is a worse answer, but silently losing it is a missing
    one, and the loop is designed to degrade rather than disappear.

    Args:
        steps: Plan steps, in the order the planner produced them.

    Returns:
        A list of waves, each a non-empty list of steps. Empty input gives ``[]``.
    """
    remaining = list(steps)
    if not remaining:
        return []

    waves: List[List[RetrievalPlanStep]] = []
    satisfied: set[str] = set()

    while remaining:
        ready = [
            step
            for step in remaining
            if all(dep in satisfied for dep in step.depends_on)
        ]

        if not ready:
            # A dependency cycle. Everything still waiting goes out together.
            logger.warning(
                "plan_dependency_cycle",
                unresolved=[step.id for step in remaining],
            )
            waves.append(list(remaining))
            break

        waves.append(ready)
        satisfied.update(step.id for step in ready)
        # Filtered by identity, not equality: two steps can carry the same id or
        # the same fields, and value equality would drop both.
        ready_ids = {id(step) for step in ready}
        remaining = [step for step in remaining if id(step) not in ready_ids]

    return waves


def sub_questions_for(steps: Sequence[RetrievalPlanStep]) -> List[SubQuestion]:
    """Render the retrieval steps of a wave as sub-questions.

    Table steps are excluded — they are executed against SQL, not retrieval, and
    handing one to the retriever would search for the *description* of a
    computation instead of performing it.
    """
    return [
        SubQuestion(question=step.question, reason=step.reason)
        for step in steps
        if step.kind is PlanStepKind.RETRIEVE
    ]


def table_steps_for(steps: Sequence[RetrievalPlanStep]) -> List[RetrievalPlanStep]:
    """The steps in a wave that must be answered by querying a table."""
    return [
        step
        for step in steps
        if step.kind is PlanStepKind.TABLE_QUERY and step.table_id
    ]


def budget_for(
    plan: RetrievalPlan | None,
    base: DeepResearchRuntimeConfig,
) -> DeepResearchRuntimeConfig:
    """Scale the loop's budget to the work the plan says is needed.

    One loop serves every approach; only the ceilings change. ``deep`` keeps whatever
    the deployment configured, because that budget is a deliberate operational choice
    and a per-query planner should not be able to raise it.

    Args:
        plan: The plan to budget for; ``None`` means no planning ran.
        base: The configured deep-research budget, already clamped.

    Returns:
        A copy of ``base`` with ``max_depth`` adjusted. Never mutates ``base``.
    """
    if plan is None:
        return base

    if plan.approach is PlanApproach.DEEP:
        return base

    ceiling = {
        # One pass and done: the planner judged the sampled evidence sufficient, so
        # reflection would spend a call to confirm what it already decided.
        PlanApproach.SINGLE_PASS: 1,
        PlanApproach.TABLE_FIRST: 2,
        PlanApproach.MULTI_STEP: 2,
    }.get(plan.approach, 1)

    depth = max(1, min(plan.max_hops, ceiling, base.max_depth))
    return replace(base, max_depth=depth)


def reflection_enabled(plan: RetrievalPlan | None) -> bool:
    """Whether a plan's approach warrants a reflection call between hops.

    A single pass has nothing to reflect on — there is no second hop for the
    reflection to inform — and skipping it there is the difference between the new
    path costing the same as the old one and costing one extra call per query.
    """
    if plan is None:
        return True
    return plan.approach is not PlanApproach.SINGLE_PASS
