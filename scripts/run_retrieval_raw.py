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
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import Query

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "packages/retrieval/sample_data/corpus.json"
DEFAULT_QUERIES = Path(__file__).resolve().parent.parent / "packages/retrieval/sample_data/queries.json"


async def run(args: argparse.Namespace) -> None:
    context = ExecutionContext()
    if args.elasticsearch:
        store = ElasticsearchSparseStore(
            url=args.elasticsearch_url,
            index_name=args.elasticsearch_index,
        )
        if args.reindex or store.count == 0:
            corpus = InMemoryCorpusStore.from_raw_path(args.corpus)
            print(f"Indexing {len(corpus.chunks)} chunks into Elasticsearch...")
            store.index_chunks(corpus.chunks, ensure_index=True)
        print(f"Elasticsearch index '{store.index_name}' document count: {store.count}")
        context.metadata["sparse_store"] = store
        extra_sparse = {"sparse_backend": "elasticsearch"}
    else:
        corpus = InMemoryCorpusStore.from_raw_path(args.corpus)
        context.metadata["corpus"] = corpus
        extra_sparse = {}

    agent = RetrievalAgent.create_with_defaults()

    if args.queries_file:
        queries_payload = json.loads(Path(args.queries_file).read_text(encoding="utf-8"))
        queries = [
            Query(
                id=item.get("id", f"q-{i}"),
                text=item["text"],
                metadata=item.get("metadata", {}),
            )
            for i, item in enumerate(queries_payload)
        ]
    elif args.query:
        queries = [
            Query(
                id="adhoc",
                text=args.query,
                metadata={
                    "query_type": args.query_type,
                    "document_type": args.document_type,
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
    parser.add_argument(
        "--elasticsearch",
        action="store_true",
        help="Use Elasticsearch BM25 (index corpus if --reindex or index empty)",
    )
    parser.add_argument("--elasticsearch-url", type=str, default="http://localhost:9200")
    parser.add_argument("--elasticsearch-index", type=str, default="chunks")
    parser.add_argument("--reindex", action="store_true", help="Re-bulk-index corpus into ES")
    args = parser.parse_args()

    if args.queries_file is None and args.query is None:
        args.queries_file = DEFAULT_QUERIES

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
