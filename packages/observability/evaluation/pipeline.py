"""
EvaluationPipeline — runs multiple evaluators over a dataset.

Supports:
  - Sequential and concurrent evaluation
  - Batch processing
  - Progress tracking
  - Report generation
  - CI/CD integration (exit code based on pass rate)
"""

from __future__ import annotations

import asyncio
from typing import List, Optional

import structlog

from packages.observability.evaluation.evaluators import BaseEvaluator
from packages.observability.evaluation.schemas import (
    EvaluationDataset,
    EvaluationReport,
    EvaluationResult,
    EvaluationSample,
)

logger = structlog.get_logger(__name__)


class EvaluationPipeline:
    """
    Runs a set of evaluators over an EvaluationDataset.

    Usage::

        pipeline = EvaluationPipeline(
            evaluators=[
                RetrievalRelevanceEvaluator(),
                HallucinationEvaluator(),
                FaithfulnessEvaluator(),
            ],
            concurrency=4,
        )
        report = await pipeline.run(dataset)
        pipeline.assert_pass_rates({"hallucination": 0.9})  # CI/CD gate
    """

    def __init__(
        self,
        evaluators: List[BaseEvaluator],
        concurrency: int = 4,
        fail_fast: bool = False,
    ) -> None:
        """
        Args:
            evaluators:  List of evaluators to run.
            concurrency: Max concurrent evaluations per evaluator.
            fail_fast:   Stop on first evaluator failure.
        """
        self._evaluators = evaluators
        self._concurrency = concurrency
        self._fail_fast = fail_fast
        self.logger = logger.bind(component="evaluation_pipeline")

    async def run(
        self,
        dataset: EvaluationDataset,
        evaluator_names: Optional[List[str]] = None,
    ) -> EvaluationReport:
        """
        Run all evaluators over the dataset.

        Args:
            dataset:         Dataset to evaluate.
            evaluator_names: Optional subset of evaluator names to run.

        Returns:
            EvaluationReport with all results and aggregate metrics.
        """
        evaluators = self._evaluators
        if evaluator_names:
            evaluators = [e for e in evaluators if e.name in evaluator_names]

        self.logger.info(
            "evaluation_pipeline_started",
            dataset=dataset.name,
            num_samples=len(dataset),
            num_evaluators=len(evaluators),
        )

        all_results: List[EvaluationResult] = []
        failed_evaluations = 0

        for evaluator in evaluators:
            self.logger.info("running_evaluator", evaluator=evaluator.name)
            try:
                results = await self._run_evaluator_concurrent(
                    evaluator, dataset.samples
                )
                all_results.extend(results)
                failed = sum(1 for r in results if not r.passed)
                failed_evaluations += failed
                self.logger.info(
                    "evaluator_completed",
                    evaluator=evaluator.name,
                    num_results=len(results),
                    num_failed=failed,
                )
            except Exception as exc:
                self.logger.error(
                    "evaluator_pipeline_error",
                    evaluator=evaluator.name,
                    error=str(exc),
                )
                if self._fail_fast:
                    raise

        report = EvaluationReport(
            dataset_name=dataset.name,
            evaluator_names=[e.name for e in evaluators],
            results=all_results,
            failed_evaluations=failed_evaluations,
        )
        report.compute_aggregates()

        self.logger.info(
            "evaluation_pipeline_completed",
            dataset=dataset.name,
            mean_scores=report.mean_scores,
            pass_rates=report.pass_rates,
        )

        return report

    async def _run_evaluator_concurrent(
        self,
        evaluator: BaseEvaluator,
        samples: List[EvaluationSample],
    ) -> List[EvaluationResult]:
        """Run evaluator over samples with bounded concurrency."""
        semaphore = asyncio.Semaphore(self._concurrency)

        async def _evaluate_one(sample: EvaluationSample) -> EvaluationResult:
            async with semaphore:
                try:
                    return await evaluator.evaluate(sample)
                except Exception as exc:
                    return EvaluationResult(
                        sample_id=sample.sample_id,
                        evaluator_name=evaluator.name,
                        score=0.0,
                        passed=False,
                        explanation=f"Error: {exc}",
                    )

        tasks = [_evaluate_one(s) for s in samples]
        return await asyncio.gather(*tasks)

    def assert_pass_rates(
        self,
        thresholds: dict[str, float],
        report: EvaluationReport,
    ) -> None:
        """
        Assert that pass rates meet thresholds (for CI/CD gates).

        Args:
            thresholds: Dict of evaluator_name -> minimum pass rate.
            report:     EvaluationReport to check.

        Raises:
            AssertionError: If any pass rate is below its threshold.
        """
        failures = []
        for evaluator_name, min_rate in thresholds.items():
            actual = report.pass_rates.get(evaluator_name, 0.0)
            if actual < min_rate:
                failures.append(
                    f"{evaluator_name}: {actual:.2%} < {min_rate:.2%} required"
                )

        if failures:
            raise AssertionError(
                "Evaluation pass rate thresholds not met:\n"
                + "\n".join(f"  - {f}" for f in failures)
            )
