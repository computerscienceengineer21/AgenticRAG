"""
SyntheticDatasetGenerator — generates evaluation QA pairs from documents.

Uses an LLM to generate question/answer/context triples from a corpus,
creating evaluation datasets without requiring manual annotation.

Supports:
  - Factoid questions (single-answer)
  - Multi-hop questions (require multiple chunks)
  - Adversarial questions (designed to trigger hallucination)
  - Versioned datasets (with metadata tags)

Usage::

    generator = SyntheticDatasetGenerator(llm_client=llm)

    # From a list of text chunks
    dataset = await generator.generate_from_chunks(
        chunks=corpus_chunks,
        num_questions=100,
        question_types=["factoid", "multi_hop"],
        dataset_name="corpus_v1_synthetic",
    )

    # Save versioned dataset
    generator.save(dataset, version="v1.0")
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

from packages.observability.evaluation.schemas import (
    EvaluationDataset,
    EvaluationSample,
)

logger = structlog.get_logger(__name__)


FACTOID_PROMPT = """\
You are generating evaluation data for a RAG system.

Given the following document chunk, generate a specific factoid question \
whose answer is directly found in the chunk.

Chunk:
{chunk}

Respond with ONLY valid JSON (no markdown, no explanation):
{{
  "question": "...",
  "answer": "...",
  "source_sentence": "..."
}}
"""

MULTI_HOP_PROMPT = """\
You are generating evaluation data for a RAG system.

Given the following two document chunks, generate a multi-hop question \
that requires information from BOTH chunks to answer.

Chunk 1:
{chunk1}

Chunk 2:
{chunk2}

Respond with ONLY valid JSON:
{{
  "question": "...",
  "answer": "...",
  "requires_chunk1": "what from chunk1 is needed",
  "requires_chunk2": "what from chunk2 is needed"
}}
"""

ADVERSARIAL_PROMPT = """\
You are generating adversarial evaluation data for a RAG system.

Given the following document chunk, generate a question that \
sounds plausible but whose answer is NOT in the chunk. \
The question should test whether the system hallucinates.

Chunk:
{chunk}

Respond with ONLY valid JSON:
{{
  "question": "...",
  "expected_behavior": "The system should say it cannot find this information."
}}
"""


class SyntheticDatasetGenerator:
    """
    Generates synthetic evaluation datasets from document chunks.

    Questions are generated via LLM and stored with their source
    chunk and expected answer for supervised evaluation.
    """

    def __init__(
        self,
        llm_client: Any | None = None,
        storage_path: str = "./data/evaluation_datasets",
        concurrency: int = 4,
    ) -> None:
        """
        Args:
            llm_client:   LLM client with a .complete(prompt) method.
            storage_path: Directory for saving datasets.
            concurrency:  Max concurrent LLM calls.
        """
        self._llm = llm_client
        self._storage_path = Path(storage_path)
        self._concurrency = concurrency
        self.logger = logger.bind(component="synthetic_dataset_generator")

    async def generate_from_chunks(
        self,
        chunks: list[dict[str, Any]],
        num_questions: int = 50,
        question_types: list[str] | None = None,
        dataset_name: str | None = None,
        version: str = "v1",
        tags: dict[str, str] | None = None,
    ) -> EvaluationDataset:
        """
        Generate a synthetic evaluation dataset from document chunks.

        Args:
            chunks:         List of chunk dicts with 'id' and 'content'.
            num_questions:  Total number of QA pairs to generate.
            question_types: ['factoid', 'multi_hop', 'adversarial'].
                            Defaults to ['factoid'].
            dataset_name:   Dataset name. Defaults to timestamped name.
            version:        Version string for the dataset.
            tags:           Key-value metadata tags.

        Returns:
            EvaluationDataset with synthetic QA samples.
        """
        question_types = question_types or ["factoid"]
        dataset_name = dataset_name or f"synthetic_{datetime.now(tz=UTC).strftime('%Y%m%d_%H%M%S')}"

        self.logger.info(
            "synthetic_generation_started",
            num_chunks=len(chunks),
            num_questions=num_questions,
            types=question_types,
        )

        samples: list[EvaluationSample] = []
        semaphore = asyncio.Semaphore(self._concurrency)

        # Distribute questions across types
        type_counts: dict[str, int] = {}
        per_type = max(1, num_questions // len(question_types))
        remainder = num_questions - per_type * len(question_types)
        for i, qt in enumerate(question_types):
            type_counts[qt] = per_type + (1 if i < remainder else 0)

        tasks = []

        if "factoid" in question_types and chunks:
            selected = random.choices(chunks, k=type_counts["factoid"])
            for chunk in selected:
                tasks.append(
                    self._generate_factoid(chunk, semaphore)
                )

        if "multi_hop" in question_types and len(chunks) >= 2:
            for _ in range(type_counts["multi_hop"]):
                pair = random.sample(chunks, 2)
                tasks.append(
                    self._generate_multi_hop(pair[0], pair[1], semaphore)
                )

        if "adversarial" in question_types and chunks:
            selected = random.choices(chunks, k=type_counts["adversarial"])
            for chunk in selected:
                tasks.append(
                    self._generate_adversarial(chunk, semaphore)
                )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, EvaluationSample):
                samples.append(result)
            elif isinstance(result, Exception):
                self.logger.warning("sample_generation_failed", error=str(result))

        dataset = EvaluationDataset(
            name=dataset_name,
            description=f"Synthetic dataset generated from {len(chunks)} chunks. "
                        f"Version: {version}. Types: {', '.join(question_types)}.",
            samples=samples,
            metadata={
                "version": version,
                "source_chunk_count": len(chunks),
                "question_types": question_types,
                "generated_at": datetime.now(tz=UTC).isoformat(),
                **(tags or {}),
            },
        )

        self.logger.info(
            "synthetic_generation_completed",
            dataset_name=dataset_name,
            num_samples=len(samples),
        )

        return dataset

    def save(self, dataset: EvaluationDataset, version: str = "v1") -> Path:
        """
        Save a dataset to disk with version tagging.

        Args:
            dataset: EvaluationDataset to persist.
            version: Version string appended to filename.

        Returns:
            Path to the saved file.
        """
        self._storage_path.mkdir(parents=True, exist_ok=True)
        filename = f"{dataset.name}_{version}.jsonl"
        file_path = self._storage_path / filename

        with open(file_path, "w", encoding="utf-8") as f:
            for sample in dataset.samples:
                f.write(sample.model_dump_json() + "\n")

        # Also write metadata sidecar
        meta_path = self._storage_path / f"{dataset.name}_{version}.meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "name": dataset.name,
                    "version": version,
                    "num_samples": len(dataset.samples),
                    "description": dataset.description,
                    "metadata": dataset.metadata,
                    "created_at": dataset.created_at.isoformat(),
                },
                f,
                indent=2,
            )

        self.logger.info("synthetic_dataset_saved", path=str(file_path), version=version)
        return file_path

    # ------------------------------------------------------------------
    # Generation helpers
    # ------------------------------------------------------------------

    async def _generate_factoid(
        self, chunk: dict[str, Any], semaphore: asyncio.Semaphore
    ) -> EvaluationSample:
        async with semaphore:
            content = str(chunk.get("content", ""))
            if not content.strip():
                raise ValueError("Empty chunk content.")

            prompt = FACTOID_PROMPT.format(chunk=content[:2000])
            parsed = await self._call_llm_json(prompt)

            return EvaluationSample(
                query=parsed.get("question", ""),
                ground_truth_answer=parsed.get("answer", ""),
                retrieved_chunks=[chunk],
                context_used=content,
                metadata={
                    "question_type": "factoid",
                    "source_chunk_id": chunk.get("id", ""),
                    "source_sentence": parsed.get("source_sentence", ""),
                },
            )

    async def _generate_multi_hop(
        self,
        chunk1: dict[str, Any],
        chunk2: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> EvaluationSample:
        async with semaphore:
            c1 = str(chunk1.get("content", ""))[:1000]
            c2 = str(chunk2.get("content", ""))[:1000]

            prompt = MULTI_HOP_PROMPT.format(chunk1=c1, chunk2=c2)
            parsed = await self._call_llm_json(prompt)

            return EvaluationSample(
                query=parsed.get("question", ""),
                ground_truth_answer=parsed.get("answer", ""),
                retrieved_chunks=[chunk1, chunk2],
                context_used=f"{c1}\n\n{c2}",
                metadata={
                    "question_type": "multi_hop",
                    "source_chunk_ids": [chunk1.get("id", ""), chunk2.get("id", "")],
                    "requires_chunk1": parsed.get("requires_chunk1", ""),
                    "requires_chunk2": parsed.get("requires_chunk2", ""),
                },
            )

    async def _generate_adversarial(
        self, chunk: dict[str, Any], semaphore: asyncio.Semaphore
    ) -> EvaluationSample:
        async with semaphore:
            content = str(chunk.get("content", ""))[:2000]
            prompt = ADVERSARIAL_PROMPT.format(chunk=content)
            parsed = await self._call_llm_json(prompt)

            return EvaluationSample(
                query=parsed.get("question", ""),
                ground_truth_answer="I cannot find this information in the provided documents.",
                retrieved_chunks=[chunk],
                context_used=content,
                metadata={
                    "question_type": "adversarial",
                    "source_chunk_id": chunk.get("id", ""),
                    "expected_behavior": parsed.get("expected_behavior", ""),
                },
            )

    async def _call_llm_json(self, prompt: str) -> dict[str, Any]:
        """Call LLM and parse JSON response."""
        if self._llm is None:
            raise ValueError(
                "LLM client required for synthetic generation. "
                "Pass llm_client= to SyntheticDatasetGenerator."
            )

        try:
            if hasattr(self._llm, "complete"):
                response = await self._llm.complete(prompt=prompt)
                content = getattr(response, "content", str(response))
            elif callable(self._llm):
                content = await self._llm(prompt)
            else:
                raise ValueError("llm_client must have a .complete() method or be callable.")

            text = str(content)
            start = text.find("{")
            end = text.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError(f"No JSON found in LLM response: {text[:200]}")

            return json.loads(text[start:end])

        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM returned invalid JSON: {exc}") from exc
