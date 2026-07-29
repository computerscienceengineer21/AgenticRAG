"""
CLI script to run offline evaluation against a dataset.

Usage::

    python -m scripts.run_evaluation \\
        --dataset ./data/evaluation_datasets/my_dataset.jsonl \\
        --output evaluation_report.json \\
        --config configs/observability.yaml

Or via make::

    make eval DATASET=./data/evaluation_datasets/my_dataset.jsonl
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG evaluation pipeline.")
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Path to evaluation dataset (.jsonl)",
    )
    parser.add_argument(
        "--output", type=str, default="evaluation_report.json",
        help="Path to save JSON report",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to observability config YAML",
    )
    parser.add_argument(
        "--evaluators", type=str, default="all",
        help=(
            "Comma-separated evaluator names to run. "
            "Options: recall_at_k,precision_at_k,mrr,ndcg,"
            "answer_relevance,"
            "context_precision,context_recall,groundedness. "
            "Default: all"
        ),
    )
    parser.add_argument(
        "--fail-threshold", type=float, default=0.0,
        help="Exit code 1 if any evaluator pass_rate < this threshold (0–1).",
    )

    args = parser.parse_args()

    # ---- 1. Setup observability -------------------------------------------
    from packages.observability.config import load_observability_config
    from packages.observability.manager import setup_observability

    config = load_observability_config(args.config)
    setup_observability(config)

    # ---- 2. Load dataset ---------------------------------------------------
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error("dataset_not_found", path=str(dataset_path))
        return 1

    from packages.observability.evaluation.schemas import (
        EvaluationDataset,
        EvaluationSample,
    )

    samples = []
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data = json.loads(line)
                    samples.append(EvaluationSample(**data))
                except Exception as exc:
                    logger.warning("sample_parse_error", error=str(exc))

    if not samples:
        logger.error("dataset_empty", path=str(dataset_path))
        return 1

    dataset = EvaluationDataset(name=dataset_path.stem, samples=samples)
    logger.info("dataset_loaded", name=dataset.name, num_samples=len(dataset))

    # ---- 3. Build evaluator list ------------------------------------------
    from packages.observability.evaluation import (
        RagasAnswerRelevanceEvaluator,
        RecallAtKEvaluator,
        PrecisionAtKEvaluator,
        MRREvaluator,
        NDCGEvaluator,
        ContextPrecisionEvaluator,
        ContextRecallEvaluator,
        GroundednessEvaluator,
        build_ragas_hf_embeddings,
        build_ragas_ollama_llm,
    )

    ragas_llm = None
    ragas_llm_error = None
    ragas_embeddings = None
    ragas_embeddings_error = None
    try:
        ragas_llm = build_ragas_ollama_llm(
            model=config.evaluation.judge_model,
            base_url=config.evaluation.judge_base_url,
            timeout_seconds=config.evaluation.judge_timeout_seconds,
        )
    except Exception as exc:
        ragas_llm_error = str(exc)
        logger.warning("ragas_judge_init_failed", error=ragas_llm_error)

    try:
        ragas_embeddings = build_ragas_hf_embeddings(
            config.evaluation.judge_embedding_model
        )
    except Exception as exc:
        ragas_embeddings_error = str(exc)
        logger.warning("ragas_embeddings_init_failed", error=ragas_embeddings_error)

    all_evaluators = [
        RecallAtKEvaluator(),
        PrecisionAtKEvaluator(),
        MRREvaluator(),
        NDCGEvaluator(),
        ContextPrecisionEvaluator(llm_client=ragas_llm, setup_error=ragas_llm_error),
        ContextRecallEvaluator(llm_client=ragas_llm, setup_error=ragas_llm_error),
        GroundednessEvaluator(llm_client=ragas_llm, setup_error=ragas_llm_error),
        RagasAnswerRelevanceEvaluator(
            llm_client=ragas_llm,
            embeddings_client=ragas_embeddings,
            setup_error=ragas_llm_error or ragas_embeddings_error,
        ),
    ]

    if args.evaluators.lower() == "all":
        evaluators = all_evaluators
    else:
        requested = {e.strip() for e in args.evaluators.split(",")}
        evaluators = [e for e in all_evaluators if e.name in requested]
        if not evaluators:
            logger.error("no_matching_evaluators", requested=args.evaluators)
            return 1

    # ---- 4. Run evaluation ------------------------------------------------
    from packages.observability.evaluation import EvaluationPipeline

    pipeline = EvaluationPipeline(
        evaluators=evaluators,
        concurrency=config.evaluation.evaluation_concurrency,
    )

    logger.info(
        "running_evaluation",
        dataset=dataset.name,
        samples=len(dataset),
        evaluators=[e.name for e in evaluators],
    )

    report = await pipeline.run(dataset)

    # ---- 5. Save report ---------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report.model_dump_json(indent=2))

    logger.info(
        "evaluation_complete",
        report=str(output_path),
        mean_scores=report.mean_scores,
        pass_rates=report.pass_rates,
    )

    # ---- 6. Print summary to stdout ---------------------------------------
    print("\n" + "=" * 60)
    print(f"Evaluation Report: {dataset.name}")
    print(f"Samples: {report.total_samples}  |  Failed: {report.failed_evaluations}")
    print("-" * 60)
    for evaluator_name in report.evaluator_names:
        mean = report.mean_scores.get(evaluator_name, 0.0)
        rate = report.pass_rates.get(evaluator_name, 0.0)
        print(f"  {evaluator_name:<35} score={mean:.4f}  pass_rate={rate:.1%}")
    print("=" * 60)
    print(f"Report saved to: {output_path}\n")

    # ---- 7. Exit code for CI/CD gate --------------------------------------
    if args.fail_threshold > 0:
        below_threshold = [
            name for name in report.evaluator_names
            if report.pass_rates.get(name, 0.0) < args.fail_threshold
        ]
        if below_threshold:
            logger.error(
                "pass_rate_threshold_not_met",
                threshold=args.fail_threshold,
                failing=below_threshold,
            )
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
