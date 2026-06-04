#!/usr/bin/env python3
"""Bulk-index a raw corpus into Elasticsearch for BM25 sparse retrieval."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.ingestion.sparse_index_agent import SparseIndexAgent
from packages.core.registry import ToolRegistry
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.shared.config import get_settings
from packages.shared.types import AgentInput

DEFAULT_CORPUS = (
    Path(__file__).resolve().parent.parent / "packages" / "retrieval" / "sample_data" / "corpus.json"
)


async def run(args: argparse.Namespace) -> None:
    corpus = InMemoryCorpusStore.from_raw_path(args.corpus)
    chunks = corpus.chunks
    print(f"Loaded {len(chunks)} chunks from {args.corpus}")

    settings = get_settings()
    es_url = args.elasticsearch_url or settings.elasticsearch.url
    es_index = args.index or settings.elasticsearch.index_name

    agent = SparseIndexAgent(ToolRegistry())
    result = await agent.execute(
        AgentInput(
            data=chunks,
            parameters={
                "elasticsearch_url": es_url,
                "elasticsearch_index": es_index,
                "reset_index": args.reset,
            },
        ),
        ExecutionContext(),
    )
    if not result.success:
        raise SystemExit(result.error)
    print(f"Indexed {result.data} into Elasticsearch index '{args.index}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index corpus chunks into Elasticsearch")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--elasticsearch-url", type=str, default="http://localhost:9200")
    parser.add_argument("--index", type=str, default="chunks")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate index")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
