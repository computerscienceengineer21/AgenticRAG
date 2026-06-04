"""
FailureClassifier — automatically classifies failed RAG queries.

Failure classes:
  - retrieval_miss        No relevant chunks retrieved (scores below threshold)
  - chunking_issue        Chunks too short / too long for the query
  - ranking_issue         Relevant chunk ranked below top-K cutoff
  - context_overflow      Context token budget exceeded, chunks discarded
  - hallucination         Answer not grounded in context
  - grounding_failure     Low faithfulness score
  - ingestion_issue       No documents found matching query domain
  - low_confidence        Query transform confidence below threshold
  - ambiguous_query       High ambiguity score, no clarification

Usage::

    classifier = FailureClassifier()

    # Classify from a ReplayResult
    report = classifier.classify_replay(replay_result, eval_result)

    # Classify a batch from evaluation reports
    reports = classifier.classify_batch(eval_report, replay_results)

    # Generate failure summary
    summary = classifier.summarise(reports)
    print(summary.top_failures)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class FailureClass(str, Enum):
    """Classification categories for failed RAG queries."""

    RETRIEVAL_MISS = "retrieval_miss"
    CHUNKING_ISSUE = "chunking_issue"
    RANKING_ISSUE = "ranking_issue"
    CONTEXT_OVERFLOW = "context_overflow"
    HALLUCINATION = "hallucination"
    GROUNDING_FAILURE = "grounding_failure"
    INGESTION_ISSUE = "ingestion_issue"
    LOW_CONFIDENCE = "low_confidence"
    AMBIGUOUS_QUERY = "ambiguous_query"
    UNKNOWN = "unknown"


@dataclass
class FailureReport:
    """
    Failure analysis for a single query execution.

    Attributes:
        trace_id:       OTel trace ID (or sample ID).
        query:          Original user query.
        failure_class:  Primary failure classification.
        all_failures:   All detected failure classes (can be multiple).
        severity:       1 (mild) – 3 (critical).
        evidence:       Reasoning behind each classification.
        metadata:       Raw signals that triggered classification.
    """

    trace_id: str
    query: str
    failure_class: FailureClass
    all_failures: list[FailureClass] = field(default_factory=list)
    severity: int = 1
    evidence: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_critical(self) -> bool:
        return self.severity >= 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "query": self.query[:200],
            "failure_class": self.failure_class.value,
            "all_failures": [f.value for f in self.all_failures],
            "severity": self.severity,
            "evidence": self.evidence,
        }


@dataclass
class FailureSummary:
    """
    Aggregate failure analysis across many queries.

    Attributes:
        total_analyzed:      Number of queries analyzed.
        total_failures:      Number of queries with at least one failure.
        top_failures:        Most common failure classes with counts.
        recurring_patterns:  Failure combinations that appear frequently.
        problematic_queries: Queries that appear in multiple failures.
        severity_breakdown:  Count by severity level.
        recommendations:     Actionable improvement suggestions.
    """

    total_analyzed: int = 0
    total_failures: int = 0
    top_failures: list[dict[str, Any]] = field(default_factory=list)
    recurring_patterns: list[dict[str, Any]] = field(default_factory=list)
    severity_breakdown: dict[str, int] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)


class FailureClassifier:
    """
    Classifies RAG query failures from span attributes and eval results.

    Thresholds are configurable — defaults are reasonable starting points.
    """

    def __init__(
        self,
        min_retrieval_score: float = 0.3,
        min_retrieved_chunks: int = 1,
        min_chunk_tokens: int = 20,
        max_chunk_tokens: int = 2000,
        max_ambiguity_score: float = 0.7,
        min_confidence_score: float = 0.4,
        hallucination_score_threshold: float = 0.5,
        faithfulness_score_threshold: float = 0.5,
        context_overflow_discard_ratio: float = 0.3,
    ) -> None:
        self._min_retrieval_score = min_retrieval_score
        self._min_retrieved_chunks = min_retrieved_chunks
        self._min_chunk_tokens = min_chunk_tokens
        self._max_chunk_tokens = max_chunk_tokens
        self._max_ambiguity = max_ambiguity_score
        self._min_confidence = min_confidence_score
        self._hallucination_threshold = hallucination_score_threshold
        self._faithfulness_threshold = faithfulness_score_threshold
        self._context_overflow_ratio = context_overflow_discard_ratio

    # ------------------------------------------------------------------
    # Single-query classification
    # ------------------------------------------------------------------

    def classify_from_spans(
        self,
        trace_id: str,
        span_attributes: dict[str, Any],
        eval_scores: dict[str, float] | None = None,
    ) -> FailureReport:
        """
        Classify failures from raw span attributes.

        Args:
            trace_id:        OTel trace ID.
            span_attributes: Merged span attributes dict from the trace.
            eval_scores:     Optional dict of evaluator_name -> score.

        Returns:
            FailureReport with primary and all detected failures.
        """
        query = str(span_attributes.get("rag.query.original", span_attributes.get("rag.query.text", "")))
        failures: list[FailureClass] = []
        evidence: dict[str, str] = {}
        metadata: dict[str, Any] = {}

        # ---- Retrieval miss ------------------------------------------------
        retrieval_scores = self._parse_json_list(
            span_attributes.get("rag.retrieval.scores", "[]")
        )
        num_results = int(span_attributes.get("rag.retrieval.num_results", len(retrieval_scores)))
        max_score = max((float(s) for s in retrieval_scores), default=0.0)

        if num_results < self._min_retrieved_chunks:
            failures.append(FailureClass.RETRIEVAL_MISS)
            evidence["retrieval_miss"] = f"Only {num_results} chunk(s) retrieved (min={self._min_retrieved_chunks})."
        elif retrieval_scores and max_score < self._min_retrieval_score:
            failures.append(FailureClass.RETRIEVAL_MISS)
            evidence["retrieval_miss"] = f"Max retrieval score {max_score:.3f} below threshold {self._min_retrieval_score}."

        metadata["retrieval_scores"] = retrieval_scores
        metadata["num_results"] = num_results

        # ---- Chunking issue ------------------------------------------------
        chunks = self._parse_json_list(span_attributes.get("rag.retrieval.chunks", "[]"))
        if chunks:
            avg_tokens = sum(
                len(str(c.get("preview", c.get("content", ""))).split()) * 1.3
                for c in chunks
            ) / len(chunks)

            if avg_tokens < self._min_chunk_tokens:
                failures.append(FailureClass.CHUNKING_ISSUE)
                evidence["chunking_issue"] = f"Average chunk size ({avg_tokens:.0f} tokens) below minimum {self._min_chunk_tokens}."
            elif avg_tokens > self._max_chunk_tokens:
                failures.append(FailureClass.CHUNKING_ISSUE)
                evidence["chunking_issue"] = f"Average chunk size ({avg_tokens:.0f} tokens) exceeds maximum {self._max_chunk_tokens}."

        # ---- Ranking issue -------------------------------------------------
        rerank_deltas = self._parse_json_list(
            span_attributes.get("rag.reranker.rank_deltas", "[]")
        )
        if rerank_deltas:
            # Check if the highest-scoring item after reranking was originally
            # ranked very low (suggesting poor initial retrieval ranking)
            top_item = min(rerank_deltas, key=lambda x: x.get("new_rank", 99))
            if isinstance(top_item, dict) and top_item.get("old_rank", 0) > 5:
                failures.append(FailureClass.RANKING_ISSUE)
                evidence["ranking_issue"] = (
                    f"Best reranked chunk was originally at rank "
                    f"{top_item['old_rank']} (moved to rank {top_item.get('new_rank', 0)})."
                )

        # ---- Context overflow ----------------------------------------------
        selected_count = int(span_attributes.get("rag.context.selected_count", 0))
        discarded_count = int(span_attributes.get("rag.context.discarded_count", 0))
        total = selected_count + discarded_count
        if total > 0 and (discarded_count / total) >= self._context_overflow_ratio:
            failures.append(FailureClass.CONTEXT_OVERFLOW)
            evidence["context_overflow"] = (
                f"{discarded_count}/{total} chunks discarded due to token budget."
            )

        # ---- Hallucination -------------------------------------------------
        eval_scores = eval_scores or {}
        hall_score = eval_scores.get("hallucination", eval_scores.get("groundedness"))
        if hall_score is not None and float(hall_score) < self._hallucination_threshold:
            failures.append(FailureClass.HALLUCINATION)
            evidence["hallucination"] = f"Hallucination/groundedness score {hall_score:.3f} below {self._hallucination_threshold}."

        # ---- Grounding failure ---------------------------------------------
        faith_score = eval_scores.get("faithfulness")
        if faith_score is not None and float(faith_score) < self._faithfulness_threshold:
            failures.append(FailureClass.GROUNDING_FAILURE)
            evidence["grounding_failure"] = f"Faithfulness score {faith_score:.3f} below {self._faithfulness_threshold}."

        # ---- Ingestion issue -----------------------------------------------
        if num_results == 0:
            failures.append(FailureClass.INGESTION_ISSUE)
            evidence["ingestion_issue"] = "Zero documents retrieved — corpus may not contain relevant content."

        # ---- Low confidence -----------------------------------------------
        confidence = float(span_attributes.get("rag.query.confidence_score", 1.0))
        if 0.0 < confidence < self._min_confidence:
            failures.append(FailureClass.LOW_CONFIDENCE)
            evidence["low_confidence"] = f"Query transform confidence {confidence:.3f} below {self._min_confidence}."

        # ---- Ambiguous query -----------------------------------------------
        ambiguity = float(span_attributes.get("rag.query.ambiguity_score", 0.0))
        if ambiguity > self._max_ambiguity:
            failures.append(FailureClass.AMBIGUOUS_QUERY)
            evidence["ambiguous_query"] = f"Ambiguity score {ambiguity:.3f} above {self._max_ambiguity}."

        # ---- Determine primary failure and severity ------------------------
        primary = failures[0] if failures else FailureClass.UNKNOWN
        severity = self._compute_severity(failures, eval_scores)

        return FailureReport(
            trace_id=trace_id,
            query=query,
            failure_class=primary,
            all_failures=failures,
            severity=severity,
            evidence=evidence,
            metadata=metadata,
        )

    def classify_replay(
        self,
        replay_result: Any,
        eval_scores: dict[str, float] | None = None,
    ) -> FailureReport:
        """
        Classify failures from a QueryReplayer ReplayResult.

        Args:
            replay_result: ReplayResult from QueryReplayer.reconstruct().
            eval_scores:   Optional evaluator scores for this trace.

        Returns:
            FailureReport.
        """
        span_attrs = getattr(replay_result, "span_attributes", {})

        # Inject data from ReplayResult fields if not in span_attrs
        if not span_attrs.get("rag.query.original") and replay_result.original_query:
            span_attrs["rag.query.original"] = replay_result.original_query
        if not span_attrs.get("rag.retrieval.num_results") and replay_result.retrieved_chunks:
            span_attrs["rag.retrieval.num_results"] = len(replay_result.retrieved_chunks)
        if replay_result.retrieval_scores:
            span_attrs["rag.retrieval.scores"] = json.dumps(replay_result.retrieval_scores)

        return self.classify_from_spans(
            trace_id=replay_result.trace_id,
            span_attributes=span_attrs,
            eval_scores=eval_scores,
        )

    # ------------------------------------------------------------------
    # Batch classification
    # ------------------------------------------------------------------

    def classify_batch(
        self,
        reports: list[Any],
        eval_scores_by_trace: dict[str, dict[str, float]] | None = None,
    ) -> list[FailureReport]:
        """
        Classify failures for a batch of ReplayResults or span dicts.

        Args:
            reports:               List of ReplayResult objects.
            eval_scores_by_trace:  Map of trace_id -> eval_scores dict.

        Returns:
            List of FailureReport objects.
        """
        eval_scores_by_trace = eval_scores_by_trace or {}
        failure_reports = []

        for item in reports:
            trace_id = getattr(item, "trace_id", str(id(item)))
            eval_scores = eval_scores_by_trace.get(trace_id)
            report = self.classify_replay(item, eval_scores)
            failure_reports.append(report)

        return failure_reports

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summarise(self, failure_reports: list[FailureReport]) -> FailureSummary:
        """
        Generate an aggregate failure summary.

        Args:
            failure_reports: List of FailureReport objects.

        Returns:
            FailureSummary with statistics and recommendations.
        """
        total = len(failure_reports)
        failures_only = [r for r in failure_reports if r.failure_class != FailureClass.UNKNOWN]

        # Count by failure class
        class_counter: Counter[str] = Counter()
        for r in failure_reports:
            for fc in r.all_failures:
                class_counter[fc.value] += 1

        top_failures = [
            {"failure_class": cls, "count": cnt, "pct": round(cnt / max(total, 1) * 100, 1)}
            for cls, cnt in class_counter.most_common(10)
        ]

        # Recurring patterns (co-occurring failures)
        pattern_counter: Counter[tuple[str, ...]] = Counter()
        for r in failure_reports:
            if len(r.all_failures) > 1:
                key = tuple(sorted(f.value for f in r.all_failures))
                pattern_counter[key] += 1

        recurring_patterns = [
            {"pattern": list(p), "count": c}
            for p, c in pattern_counter.most_common(5)
            if c > 1
        ]

        # Severity breakdown
        sev_counter: Counter[int] = Counter(r.severity for r in failure_reports)
        severity_breakdown = {f"severity_{k}": v for k, v in sev_counter.items()}

        # Recommendations
        recommendations = self._generate_recommendations(class_counter, total)

        logger.info(
            "failure_summary_generated",
            total=total,
            failures=len(failures_only),
            top_class=top_failures[0]["failure_class"] if top_failures else "none",
        )

        return FailureSummary(
            total_analyzed=total,
            total_failures=len(failures_only),
            top_failures=top_failures,
            recurring_patterns=recurring_patterns,
            severity_breakdown=severity_breakdown,
            recommendations=recommendations,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_severity(
        self,
        failures: list[FailureClass],
        eval_scores: dict[str, float] | None,
    ) -> int:
        """Map failure classes to severity 1–3."""
        if not failures:
            return 1

        critical_classes = {
            FailureClass.HALLUCINATION,
            FailureClass.GROUNDING_FAILURE,
            FailureClass.INGESTION_ISSUE,
        }
        major_classes = {
            FailureClass.RETRIEVAL_MISS,
            FailureClass.CONTEXT_OVERFLOW,
            FailureClass.RANKING_ISSUE,
        }

        has_critical = any(f in critical_classes for f in failures)
        has_major = any(f in major_classes for f in failures)

        if has_critical:
            return 3
        if has_major or len(failures) > 2:
            return 2
        return 1

    @staticmethod
    def _parse_json_list(value: Any) -> list[Any]:
        if isinstance(value, list):
            return value
        if not value:
            return []
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []

    @staticmethod
    def _generate_recommendations(
        class_counter: Counter[str],
        total: int,
    ) -> list[str]:
        """Generate actionable recommendations from failure patterns."""
        recs = []

        pct = lambda cls: class_counter.get(cls, 0) / max(total, 1) * 100  # noqa: E731

        if pct(FailureClass.RETRIEVAL_MISS.value) > 20:
            recs.append(
                "High retrieval miss rate (>20%): consider switching to hybrid retrieval, "
                "increasing top_k, or expanding the corpus."
            )
        if pct(FailureClass.CHUNKING_ISSUE.value) > 15:
            recs.append(
                "Chunking issues detected (>15%): review chunk size — small chunks lose context, "
                "large chunks dilute relevance signals."
            )
        if pct(FailureClass.HALLUCINATION.value) > 10:
            recs.append(
                "Hallucination rate above 10%: add a faithfulness guard prompt, "
                "reduce LLM temperature, or improve context quality."
            )
        if pct(FailureClass.CONTEXT_OVERFLOW.value) > 15:
            recs.append(
                "Context overflow in >15% of queries: increase token budget, "
                "enable reranking to surface better chunks, or use summarisation."
            )
        if pct(FailureClass.AMBIGUOUS_QUERY.value) > 20:
            recs.append(
                "High ambiguity rate (>20%): enable clarification flows or "
                "strengthen query rewriting in QueryTransformAgent."
            )
        if pct(FailureClass.INGESTION_ISSUE.value) > 5:
            recs.append(
                "Ingestion issues (>5%): verify that all document domains are "
                "indexed and embeddings are current."
            )
        if pct(FailureClass.RANKING_ISSUE.value) > 20:
            recs.append(
                "Poor initial ranking (>20%): improve embedding quality or "
                "enable a cross-encoder reranker."
            )

        if not recs:
            recs.append("No dominant failure class — system is performing within normal bounds.")

        return recs
