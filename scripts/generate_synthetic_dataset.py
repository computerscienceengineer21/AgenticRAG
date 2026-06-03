"""
CLI script to generate synthetic evaluation datasets from a corpus.

Usage::

    python -m scripts.generate_synthetic_dataset \\
        --corpus ./data/corpus.jsonl \\
        --num-questions 100 \\
        --types factoid,multi_hop \\
        --output ./data/evaluation_datasets/synthetic_v1.jsonl

Or via make::

    make eval-generate CORPUS=./data/corpus.jsonl N=100 TYPES=factoid,multi_hop

Corpus format (one JSON object per line)::

    {"id": "chunk_001", "content": "...", "source": "doc1.pdf"}
    {"id": "chunk_002", "content": "...", "source": "doc1.pdf"}
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic evaluation dataset from a corpus."
    )
    parser.add_argument(
        "--corpus", type=str, required=True,
        help="Path to corpus JSONL file (one chunk per line).",
    )
    parser.add_argument(
        "--num-questions", type=int, default=50,
        help="Number of QA pairs to generate.",
    )
    parser.add_argument(
        "--types", type=str, default="factoid",
        help="Comma-separated question types: factoid, multi_hop, adversarial.",
    )
    parser.add_argument(
        "--output", type=str, default="./data/evaluation_datasets/synthetic_dataset.jsonl",
        help="Output path for the generated dataset.",
    )
    parser.add_argument(
        "--version", type=str, default="v1",
        help="Version tag for the dataset.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to observability config YAML.",
    )
    parser.add_argument(
        "--llm-provider", type=str, default="openai",
        help="LLM provider for generation: openai, anthropic, ollama.",
    )
    parser.add_argument(
        "--llm-model", type=str, default="gpt-4o-mini",
        help="LLM model to use for generation.",
    )

    args = parser.parse_args()

    # ---- 1. Load corpus ---------------------------------------------------
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        logger.error("corpus_not_found", path=str(corpus_path))
        return 1

    chunks: list[dict] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    chunks.append(json.loads(line))
                except Exception as exc:
                    logger.warning("chunk_parse_error", error=str(exc))

    if not chunks:
        logger.error("corpus_empty", path=str(corpus_path))
        return 1

    logger.info("corpus_loaded", num_chunks=len(chunks))

    # ---- 2. Build LLM client ---------------------------------------------
    llm_client = None
    try:
        if args.llm_provider == "openai":
            from packages.retrieval.query_transform.llm.factory import LLMClientFactory
            from packages.retrieval.query_transform.schemas import LLMProviderConfig
            llm_cfg = LLMProviderConfig(provider="openai", model=args.llm_model)
            llm_client = LLMClientFactory.create(llm_cfg)
        elif args.llm_provider == "anthropic":
            from packages.retrieval.query_transform.llm.factory import LLMClientFactory
            from packages.retrieval.query_transform.schemas import LLMProviderConfig
            llm_cfg = LLMProviderConfig(provider="anthropic", model=args.llm_model)
            llm_client = LLMClientFactory.create(llm_cfg)
        else:
            logger.warning("unsupported_llm_provider", provider=args.llm_provider)
    except Exception as exc:
        logger.warning("llm_client_init_failed", error=str(exc))
        logger.info("continuing_without_llm_client")

    # ---- 3. Generate dataset ---------------------------------------------
    from packages.observability.evaluation.synthetic_generator import SyntheticDatasetGenerator

    output_path = Path(args.output)
    generator = SyntheticDatasetGenerator(
        llm_client=llm_client,
        storage_path=str(output_path.parent),
    )

    question_types = [t.strip() for t in args.types.split(",")]
    dataset_name = output_path.stem

    dataset = await generator.generate_from_chunks(
        chunks=chunks,
        num_questions=args.num_questions,
        question_types=question_types,
        dataset_name=dataset_name,
        version=args.version,
    )

    # ---- 4. Save dataset -------------------------------------------------
    saved_path = generator.save(dataset, version=args.version)

    print(f"\nSynthetic dataset generated:")
    print(f"  Samples:  {len(dataset.samples)}")
    print(f"  Types:    {', '.join(question_types)}")
    print(f"  Version:  {args.version}")
    print(f"  Saved to: {saved_path}\n")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
