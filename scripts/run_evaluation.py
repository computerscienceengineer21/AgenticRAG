"""
CLI script to run offline evaluation against a dataset.
"""

import asyncio
import argparse
import sys
from pathlib import Path

import structlog
from packages.observability.config import load_observability_config
from packages.observability.manager import setup_observability
from packages.observability.evaluation import (
    EvaluationPipeline,
    DatasetGenerator,
    RetrievalRelevanceEvaluator,
    HallucinationEvaluator,
    FaithfulnessEvaluator,
    AnswerRelevanceEvaluator,
)

logger = structlog.get_logger(__name__)


async def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation pipeline.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to evaluation dataset (.jsonl)")
    parser.add_argument("--output", type=str, default="evaluation_report.json", help="Path to save report")
    parser.add_argument("--config", type=str, help="Path to observability config")
    
    args = parser.parse_args()
    
    # 1. Setup observability
    config = load_observability_config(args.config)
    setup_observability(config)
    
    # 2. Load dataset
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error("dataset_not_found", path=str(dataset_path))
        sys.exit(1)
        
    generator = DatasetGenerator(storage_path=dataset_path.parent)
    dataset = generator.load_dataset(dataset_path.stem)
    
    # 3. Setup pipeline
    pipeline = EvaluationPipeline(
        evaluators=[
            RetrievalRelevanceEvaluator(),
            HallucinationEvaluator(),
            FaithfulnessEvaluator(),
            AnswerRelevanceEvaluator(),
        ],
        config=config.evaluation,
    )
    
    # 4. Run evaluation
    logger.info("running_evaluation", dataset=dataset.name, samples=len(dataset))
    report = await pipeline.run(dataset)
    
    # 5. Save report
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        f.write(report.model_dump_json(indent=2))
        
    logger.info("evaluation_complete", report=str(output_path))
    
    # 6. Exit with status
    if report.failed_evaluations > 0:
        logger.error("evaluation_thresholds_not_met", failures=report.failed_evaluations)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
