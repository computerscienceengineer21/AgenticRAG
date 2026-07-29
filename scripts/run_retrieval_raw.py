#!/usr/bin/env python3
"""
Run RetrievalAgent against raw corpus files (retrieval-only smoke test).

Usage:
  python scripts/run_retrieval_raw.py
  python scripts/run_retrieval_raw.py --corpus path/to/corpus.json --query "hybrid BM25"
  python scripts/run_retrieval_raw.py --strategy hybrid --alpha 0.7 --fusion alpha
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.retrieval.raw_corpus import load_chunks_from_raw_path
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.config import get_settings
from packages.shared.types import Query

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "packages/retrieval/sample_data/corpus.json"
DEFAULT_QUERIES = Path(__file__).resolve().parent.parent / "packages/retrieval/sample_data/queries.json"


async def run(args: argparse.Namespace) -> None:
    context = ExecutionContext()
    settings = get_settings()
    corpus_id = args.corpus_id or f"raw-{Path(args.corpus).stem}"
    chunks = load_chunks_from_raw_path(args.corpus)
    for chunk in chunks:
        chunk.metadata = {
            **dict(chunk.metadata or {}),
            "corpus_id": corpus_id,
        }

    vector_store = QdrantVectorStore(
        url=settings.vector_store.qdrant_url,
        collection_name=args.collection_name,
    )
    if args.reindex:
        vector_store.reset()
    vector_count = vector_store.upsert_chunks(chunks)
    context.metadata["vector_store"] = vector_store

    store = ElasticsearchSparseStore.from_settings()
    if args.reindex:
        store.ensure_index(delete_existing=True)
    indexed = store.index_chunks(chunks)
    context.metadata["sparse_store"] = store
    extra_sparse = {"sparse_backend": "elasticsearch"}

    print(
        f"Prepared durable corpus '{corpus_id}' "
        f"(Qdrant upserts={vector_count}, Elasticsearch indexed={indexed})"
    )

    agent = RetrievalAgent.create_with_defaults()

    if args.queries_file:
        queries_payload = json.loads(Path(args.queries_file).read_text(encoding="utf-8"))
        queries = [
            Query(
                id=item.get("id", f"q-{i}"),
                text=item["text"],
                metadata={
                    **dict(item.get("metadata", {})),
                    "corpus_id": corpus_id,
                    "metadata_filters": {
                        **dict((item.get("metadata") or {}).get("metadata_filters") or {}),
                        "corpus_id": corpus_id,
                    },
                },
            )
            for i, item in enumerate(queries_payload)
        ]
    elif args.query:
        queries = [
            Query(
                id="adhoc",
                text=args.query,
                metadata={
                    "corpus_id": corpus_id,
                    "query_type": args.query_type,
                    "document_type": args.document_type,
                    "metadata_filters": {
                        "corpus_id": corpus_id,
                    },
                },
            )
        ]
    else:
        raise SystemExit("Provide --query or --queries-file")

    for query in queries:
        extra = dict(extra_sparse)
        if args.strategy:
            extra["strategy"] = args.strategy
        if args.fusion:
            extra["fusion"] = args.fusion
        if args.alpha is not None:
            extra["alpha"] = args.alpha
        if args.top_k is not None:
            extra["top_k"] = args.top_k

        result = await agent.retrieve(query, context=context, **extra)
        params = agent.build_parameters(query, extra=extra or None)

        print("\n" + "=" * 60)
        print(f"Query: {query.text}")
        print(f"Routing: {params}")
        print(f"Returned: {len(result.chunks)} chunks")
        for chunk, score in zip(result.chunks, result.scores):
            preview = chunk.content[:120].replace("\n", " ")
            print(f"  [{score:.4f}] {chunk.id}: {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval-only smoke test on raw data")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Corpus file or directory")
    parser.add_argument("--queries-file", type=Path, default=None, help="JSON list of queries")
    parser.add_argument("--query", type=str, default=None, help="Single ad-hoc query text")
    parser.add_argument("--query-type", type=str, default="ambiguous")
    parser.add_argument("--document-type", type=str, default="unstructured")
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--fusion", type=str, default=None, choices=["alpha", "rrf"])
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--corpus-id", type=str, default=None)
    parser.add_argument("--collection-name", type=str, default=f"raw-smoke-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--reindex", action="store_true")
    args = parser.parse_args()

    if args.queries_file is None and args.query is None:
        args.queries_file = DEFAULT_QUERIES

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
