"""Schemas for the deep research loop.

The ``Deep*`` models are parsed out of LLM responses via
``BaseLLMClient.complete_structured``. ``HopRecord`` and ``DeepResearchReport``
are internal bookkeeping surfaced to the UI through ``execution_debug``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

# Absolute ceiling on reasoning depth, independent of configuration. A
# misconfigured ``DEEP_RAG_MAX_DEPTH`` can never push the loop past this.
HARD_DEPTH_CAP = 10

Confidence = Literal["low", "medium", "high"]


class SubQuestion(BaseModel):
    """A single retrieval sub-question proposed by the planning step."""

    question: str = Field(description="Self-contained question to retrieve for")
    reason: str = Field(default="", description="Why this is needed to answer the original query")


class DeepPlan(BaseModel):
    """Output of one planning call: what to look up next, or stop."""

    sufficient: bool = Field(
        default=False,
        description="True when the gathered evidence already answers the original query",
    )
    reasoning: str = Field(default="", description="Short rationale for this hop")
    sub_questions: list[SubQuestion] = Field(default_factory=list)


class DeepReflection(BaseModel):
    """Output of one reflection call: what is known and what is still missing."""

    sufficient: bool = Field(default=False)
    known_facts: list[str] = Field(default_factory=list)
    remaining_gaps: list[str] = Field(default_factory=list)


class Operand(BaseModel):
    """One quoted input to a computation.

    ``value`` is the figure exactly as the document writes it — ``"1,077.68"``,
    ``"₹2.5 lakh"`` — because parsing is this system's job, not the model's, and
    because the quoted form is what a reader checks against the source.
    """

    value: str = Field(description="The figure exactly as written in the evidence")
    unit: str | None = Field(
        default=None,
        description="Scale stated or implied for this figure: billion, crore, lakh, %",
    )
    currency: str | None = Field(default=None, description="INR, USD, … when stated")
    source_chunk_id: str = Field(default="", description="Chunk the figure was read from")
    quote: str = Field(default="", description="The sentence or cell it came from")


class Computation(BaseModel):
    """A computation the model proposes but does not perform.

    The model is good at finding the right figures and poor at arithmetic, so it
    states *which* values to combine and *how*; the result is computed from this by
    ``packages.numeric``. That keeps the answer's numbers exact and makes a
    mis-stated total detectable rather than invisible.
    """

    operation: str = Field(
        default="",
        description="add, subtract, total, average, min, max, count, difference, "
        "multiply, divide, ratio, percent_of, percent_change",
    )
    operands: list[Operand] = Field(default_factory=list)
    explanation: str = Field(
        default="", description="Plain-language description of what is being computed"
    )


class DeepSynthesis(BaseModel):
    """Final deep answer.

    Mirrors the field names ``StructuredGeneration`` already emits so the
    downstream response builders need no special-casing, plus the derivation
    fields which record how a computed value was obtained.
    """

    answer: str = Field(default="")
    confidence: Confidence = Field(default="low")
    missing_information: bool = Field(default=False)
    computation: Computation | None = Field(
        default=None,
        description="The computation to perform, when the answer is a derived value",
    )
    derivation: str | None = Field(
        default=None,
        description="Human-readable working. Populated from the computed result when a "
        "computation is supplied; retained as a free-text fallback otherwise.",
    )
    source_chunks: list[str] = Field(default_factory=list)


@dataclass
class HopRecord:
    """One executed retrieval hop, surfaced in the debug panel."""

    question: str
    reason: str
    depth: int
    chunks_found: int = 0
    new_chunks: int = 0
    duration_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for ``execution_debug``."""
        return {
            "question": self.question,
            "reason": self.reason,
            "depth": self.depth,
            "chunks_found": self.chunks_found,
            "new_chunks": self.new_chunks,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


@dataclass
class DeepResearchReport:
    """Summary of a deep research run, attached to ``execution_debug``."""

    engaged: bool = False
    trigger_reason: str | None = None
    depth_reached: int = 0
    hops_used: int = 0
    stopped_because: str | None = None
    derivation: str | None = None
    evidence_chunks: int = 0
    duration_ms: int = 0
    sub_questions: list[HopRecord] = field(default_factory=list)
    known_facts: list[str] = field(default_factory=list)
    remaining_gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for ``execution_debug``."""
        return {
            "engaged": self.engaged,
            "trigger_reason": self.trigger_reason,
            "depth_reached": self.depth_reached,
            "hops_used": self.hops_used,
            "stopped_because": self.stopped_because,
            "derivation": self.derivation,
            "evidence_chunks": self.evidence_chunks,
            "duration_ms": self.duration_ms,
            "sub_questions": [hop.to_dict() for hop in self.sub_questions],
            "known_facts": list(self.known_facts),
            "remaining_gaps": list(self.remaining_gaps),
        }
