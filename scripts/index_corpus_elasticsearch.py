#!/usr/bin/env python3
"""Bulk-index a raw corpus into Elasticsearch for BM25 sparse retrieval."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.ingestion.sparse_index_agent import SparseIndexAgent
from packages.retrieval.raw_corpus import load_chunks_from_raw_path
from packages.shared.config import get_settings
from packages.shared.types import AgentInput

DEFAULT_CORPUS = (
    Path(__file__).resolve().parent.parent / "packages" / "retrieval" / "sample_data" / "corpus.json"
)


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    chunks = load_chunks_from_raw_path(args.corpus)
    for chunk in chunks:
        chunk.metadata = {
            **dict(chunk.metadata or {}),
            "corpus_id": args.corpus_id,
        }
    print(f"Loaded {len(chunks)} chunks from {args.corpus}")

    agent = SparseIndexAgent(ToolRegistry())
    result = await agent.execute(
        AgentInput(data=chunks, parameters={}),
        ExecutionContext(),
    )
    if not result.success:
        raise SystemExit(result.error)
    print(
        f"Indexed {result.data} into Elasticsearch index "
        f"'{settings.elasticsearch.index_name}' at {settings.elasticsearch.url}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index corpus chunks into Elasticsearch (ES config from .env only)"
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--corpus-id", type=str, default="raw-corpus")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
