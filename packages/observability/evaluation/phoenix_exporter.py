"""
PhoenixExporter — uploads evaluation datasets to Arize Phoenix.

Allows persisting EvaluationDataset objects to Arize Phoenix for:
  - Visual inspection of samples
  - Historical tracking of evaluation runs
  - Comparison across different experiments

Design:
  - Uses Phoenix's HTTP API (or library if available)
  - Asynchronous and non-blocking
  - Graceful failure handling
"""

from __future__ import annotations

from typing import Any

import httpx
import structlog

from packages.observability.config import ObservabilityConfig
from packages.observability.evaluation.schemas import EvaluationDataset

logger = structlog.get_logger(__name__)


class PhoenixExporter:
    """
    Exporter for uploading datasets to Arize Phoenix.

    Usage::

        exporter = PhoenixExporter(config)
        await exporter.export_dataset(dataset)
    """

    def __init__(self, config: ObservabilityConfig) -> None:
        """
        Args:
            config: Observability configuration.
        """
        self._config = config
        self._endpoint = f"{config.phoenix.collector_endpoint}/v1/datasets"
        self.logger = logger.bind(component="phoenix_exporter")

    async def export_dataset(
        self,
        dataset: EvaluationDataset,
    ) -> bool:
        """
        Upload an EvaluationDataset to Phoenix.

        Args:
            dataset: The dataset to upload.

        Returns:
            True if successful, False otherwise.
        """
        if not self._config.phoenix.enabled:
            self.logger.info("phoenix_disabled_skipping_export")
            return False

        self.logger.info(
            "exporting_dataset_to_phoenix",
            dataset_name=dataset.name,
            num_samples=len(dataset),
        )

        try:
            # Prepare the payload in Phoenix format
            # Phoenix expects a specific schema for datasets
            payload = self._prepare_payload(dataset)

            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self._endpoint,
                    json=payload,
                )

                if response.status_code in (200, 201):
                    self.logger.info(
                        "dataset_exported_successfully",
                        dataset_name=dataset.name,
                        status_code=response.status_code,
                    )
                    return True
                else:
                    self.logger.error(
                        "dataset_export_failed",
                        dataset_name=dataset.name,
                        status_code=response.status_code,
                        response=response.text,
                    )
                    return False

        except Exception as exc:
            self.logger.error(
                "dataset_export_error",
                dataset_name=dataset.name,
                error=str(exc),
            )
            return False

    def _prepare_payload(self, dataset: EvaluationDataset) -> dict[str, Any]:
        """
        Convert EvaluationDataset to Phoenix-compatible format.

        Phoenix typically expects a JSON format that maps to its
        internal representation of inputs, outputs, and metadata.
        """
        samples_data = []
        for sample in dataset.samples:
            samples_data.append({
                "input": {
                    "query": sample.query,
                    "rewritten_queries": sample.rewritten_queries,
                },
                "output": {
                    "response": sample.response,
                    "context": sample.context_used,
                },
                "metadata": {
                    "trace_id": sample.trace_id,
                    "request_id": sample.request_id,
                    **sample.metadata,
                },
                "retrieval": {
                    "chunks": sample.retrieved_chunks,
                    "scores": sample.retrieval_scores,
                }
            })

        return {
            "name": dataset.name,
            "description": dataset.description,
            "samples": samples_data,
            "metadata": dataset.metadata,
        }
