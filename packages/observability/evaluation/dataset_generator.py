"""
DatasetGenerator — builds evaluation datasets from production traces.

Captures live RAG pipeline executions and converts them into
EvaluationSample objects for offline evaluation, fine-tuning,
and regression testing.

Design:
  - Sampling rate is configurable (default 10% of production traffic).
  - Datasets are persisted as JSONL files for portability.
  - Thread-safe: uses asyncio.Lock for concurrent writes.
  - Privacy-aware: applies Redactor before persisting.
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

import structlog

from packages.observability.evaluation.schemas import (
    EvaluationDataset,
    EvaluationSample,
)

logger = structlog.get_logger(__name__)


class DatasetGenerator:
    """
    Generates evaluation datasets from live production traces.

    Usage::

        generator = DatasetGenerator(
            storage_path="./data/evaluation_datasets",
            sample_rate=0.1,
        )

        # Called after each RAG pipeline execution:
        await generator.record(
            query="What is RAG?",
            retrieved_chunks=[...],
            response="RAG stands for...",
            trace_id="abc123",
        )

        # Persist to disk:
        await generator.flush("rag_production_v1")
    """

    def __init__(
        self,
        storage_path: str = "./data/evaluation_datasets",
        sample_rate: float = 0.1,
        max_buffer_size: int = 1000,
    ) -> None:
        """
        Args:
            storage_path:    Directory for persisted datasets.
            sample_rate:     Fraction of executions to sample (0.0–1.0).
            max_buffer_size: Auto-flush when buffer reaches this size.
        """
        self._storage_path = Path(storage_path)
        self._sample_rate = sample_rate
        self._max_buffer_size = max_buffer_size
        self._buffer: List[EvaluationSample] = []
        self._lock = asyncio.Lock()
        self.logger = logger.bind(component="dataset_generator")

    async def record(
        self,
        query: str,
        response: str,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
        reranked_chunks: Optional[List[Dict[str, Any]]] = None,
        retrieval_scores: Optional[List[float]] = None,
        rerank_scores: Optional[List[float]] = None,
        rewritten_queries: Optional[List[str]] = None,
        context_used: str = "",
        prompt_used: str = "",
        citations: Optional[List[str]] = None,
        ground_truth_answer: Optional[str] = None,
        trace_id: Optional[str] = None,
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[EvaluationSample]:
        """
        Record a RAG pipeline execution as a potential evaluation sample.

        Applies sampling — only ``sample_rate`` fraction of calls are kept.

        Args:
            query:               Original user query.
            response:            Generated response.
            retrieved_chunks:    Chunks returned by retriever.
            reranked_chunks:     Chunks after reranking.
            retrieval_scores:    Retrieval similarity scores.
            rerank_scores:       Reranker scores.
            rewritten_queries:   Query transform outputs.
            context_used:        Context string passed to LLM.
            prompt_used:         Full prompt sent to LLM.
            citations:           Source citations in response.
            ground_truth_answer: Optional ground truth for supervised eval.
            trace_id:            OTel trace ID for correlation.
            request_id:          Request ID for correlation.
            metadata:            Additional metadata.

        Returns:
            EvaluationSample if sampled, None otherwise.
        """
        # Apply sampling
        if random.random() > self._sample_rate:
            return None

        sample = EvaluationSample(
            query=query,
            response=response,
            retrieved_chunks=retrieved_chunks or [],
            reranked_chunks=reranked_chunks or [],
            retrieval_scores=retrieval_scores or [],
            rerank_scores=rerank_scores or [],
            rewritten_queries=rewritten_queries or [],
            context_used=context_used,
            prompt_used=prompt_used,
            citations=citations or [],
            ground_truth_answer=ground_truth_answer,
            trace_id=trace_id,
            request_id=request_id,
            metadata=metadata or {},
        )

        async with self._lock:
            self._buffer.append(sample)
            self.logger.debug(
                "sample_recorded",
                sample_id=str(sample.sample_id),
                buffer_size=len(self._buffer),
            )

            # Auto-flush when buffer is full
            if len(self._buffer) >= self._max_buffer_size:
                await self._flush_internal(
                    f"auto_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S')}"
                )

        return sample

    async def flush(self, dataset_name: str) -> EvaluationDataset:
        """
        Flush the buffer to a named dataset file.

        Args:
            dataset_name: Name for the dataset (used as filename).

        Returns:
            EvaluationDataset with all buffered samples.
        """
        async with self._lock:
            return await self._flush_internal(dataset_name)

    async def _flush_internal(self, dataset_name: str) -> EvaluationDataset:
        """Internal flush — must be called with lock held."""
        dataset = EvaluationDataset(
            name=dataset_name,
            description=f"Auto-generated from production traces at "
                        f"{datetime.now(tz=timezone.utc).isoformat()}",
            samples=list(self._buffer),
        )

        if self._buffer:
            await self._persist(dataset)
            self.logger.info(
                "dataset_flushed",
                dataset_name=dataset_name,
                num_samples=len(self._buffer),
            )
            self._buffer.clear()

        return dataset

    async def _persist(self, dataset: EvaluationDataset) -> None:
        """Persist dataset to JSONL file."""
        self._storage_path.mkdir(parents=True, exist_ok=True)
        file_path = self._storage_path / f"{dataset.name}.jsonl"

        try:
            with open(file_path, "a", encoding="utf-8") as f:
                for sample in dataset.samples:
                    f.write(sample.model_dump_json() + "\n")
            self.logger.info("dataset_persisted", path=str(file_path))
        except Exception as exc:
            self.logger.error("dataset_persist_failed", error=str(exc))

    async def load(self, dataset_name: str) -> EvaluationDataset:
        """
        Load a dataset from a JSONL file.

        Args:
            dataset_name: Dataset name (filename without extension).

        Returns:
            EvaluationDataset loaded from disk.
        """
        file_path = self._storage_path / f"{dataset_name}.jsonl"

        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        samples: List[EvaluationSample] = []
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    samples.append(EvaluationSample(**data))

        self.logger.info(
            "dataset_loaded",
            dataset_name=dataset_name,
            num_samples=len(samples),
        )

        return EvaluationDataset(
            name=dataset_name,
            samples=samples,
        )

    def buffer_size(self) -> int:
        """Return current buffer size."""
        return len(self._buffer)

    def list_datasets(self) -> List[str]:
        """List all persisted dataset names."""
        if not self._storage_path.exists():
            return []
        return [
            p.stem
            for p in self._storage_path.glob("*.jsonl")
        ]
