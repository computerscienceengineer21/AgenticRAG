"""
CLI script to analyse failures from an evaluation report.

Usage::

    python -m scripts.analyse_failures \\
        --report evaluation_report.json \\
        --output failure_summary.json

Or via make::

    make failures REPORT=evaluation_report.json
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify and summarise failures from an evaluation report."
    )
    parser.add_argument(
        "--report", type=str, required=True,
        help="Path to evaluation report JSON (output of run_evaluation.py).",
    )
    parser.add_argument(
        "--output", type=str, default="failure_summary.json",
        help="Path to save failure summary JSON.",
    )
    parser.add_argument(
        "--min-retrieval-score", type=float, default=0.3,
        help="Minimum acceptable retrieval score (below = retrieval_miss).",
    )
    parser.add_argument(
        "--hallucination-threshold", type=float, default=0.5,
        help="Minimum hallucination/groundedness score (below = hallucination failure).",
    )
    parser.add_argument(
        "--min-confidence", type=float, default=0.4,
        help="Minimum query transform confidence score.",
    )

    args = parser.parse_args()

    # ---- 1. Load evaluation report ----------------------------------------
    report_path = Path(args.report)
    if not report_path.exists():
        logger.error("report_not_found", path=str(report_path))
        return 1

    with open(report_path, encoding="utf-8") as f:
        report_data = json.load(f)

    results = report_data.get("results", [])
    if not results:
        print(f"No evaluation results found in {report_path}.")
        return 0

    # ---- 2. Build per-sample eval scores ----------------------------------
    # Group scores by sample_id
    from collections import defaultdict
    scores_by_sample: dict[str, dict[str, float]] = defaultdict(dict)
    for r in results:
        sample_id = r.get("sample_id", "")
        evaluator = r.get("evaluator_name", "")
        score = float(r.get("score", 0.0))
        scores_by_sample[sample_id][evaluator] = score

    # ---- 3. Build lightweight span-attribute proxies from results ----------
    # We don't have full span data here, so we reconstruct from eval scores
    from packages.observability.failure.classifier import FailureClassifier

    classifier = FailureClassifier(
        min_retrieval_score=args.min_retrieval_score,
        hallucination_score_threshold=args.hallucination_threshold,
        min_confidence_score=args.min_confidence,
    )

    failure_reports = []
    for sample_id, eval_scores in scores_by_sample.items():
        # Build a minimal span_attributes proxy from available scores
        span_attrs: dict[str, str | float | int] = {}

        # Map evaluation scores to span attributes for classifier signals
        if "retrieval_relevance" in eval_scores:
            # Use retrieval relevance as a proxy for retrieval score
            span_attrs["rag.retrieval.num_results"] = (
                1 if eval_scores["retrieval_relevance"] > 0 else 0
            )
        if "hallucination" in eval_scores:
            pass  # passed directly as eval_scores
        if "groundedness" in eval_scores:
            pass

        report = classifier.classify_from_spans(
            trace_id=sample_id,
            span_attributes=span_attrs,
            eval_scores=eval_scores,
        )
        failure_reports.append(report)

    # ---- 4. Summarise -------------------------------------------------------
    summary = classifier.summarise(failure_reports)

    # ---- 5. Output ----------------------------------------------------------
    output_data = {
        "source_report": str(report_path),
        "total_analyzed": summary.total_analyzed,
        "total_failures": summary.total_failures,
        "failure_rate": round(
            summary.total_failures / max(summary.total_analyzed, 1) * 100, 1
        ),
        "top_failures": summary.top_failures,
        "recurring_patterns": summary.recurring_patterns,
        "severity_breakdown": summary.severity_breakdown,
        "recommendations": summary.recommendations,
        "individual_failures": [r.to_dict() for r in failure_reports if r.all_failures],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    # ---- 6. Print to stdout ------------------------------------------------
    print("\n" + "=" * 65)
    print(f"Failure Analysis: {report_path.name}")
    print(f"Total analyzed: {summary.total_analyzed}  |  Failures: {summary.total_failures}  "
          f"({output_data['failure_rate']}%)")
    print("-" * 65)

    if summary.top_failures:
        print("Top Failure Classes:")
        for item in summary.top_failures[:5]:
            print(f"  {item['failure_class']:<30} count={item['count']}  ({item['pct']}%)")
    else:
        print("  No failures detected.")

    if summary.recurring_patterns:
        print("\nRecurring Co-occurring Failures:")
        for p in summary.recurring_patterns[:3]:
            print(f"  {' + '.join(p['pattern'])}  (x{p['count']})")

    print("\nRecommendations:")
    for rec in summary.recommendations:
        print(f"  • {rec}")

    print("=" * 65)
    print(f"Failure summary saved to: {output_path}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
