#!/usr/bin/env python3
"""
Mr. TyDi retrieval benchmark with BGE-M3 + ChromaDB (open parquet, no HF gate).

Examples:
  # Fast (recommended first run): train split, passages bundled in dataset
  python scripts/run_mr_tydi_retrieval.py --language english --split train --corpus-mode train_passages --reindex

  # Standard dev eval (downloads corpus shards; may take time)
  python scripts/run_mr_tydi_retrieval.py --language english --split dev --corpus-mode gold --query-limit 50 --reindex
  python scripts/run_mr_tydi_retrieval.py --strategy hybrid --dense-backend bge_m3 --fusion alpha --alpha 0.7
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.ingestion.sparse_index_agent import SparseIndexAgent
from packages.retrieval.mr_tydi.loader import MR_TYDI_LANGUAGES, MrTydiRetrievalBenchmark
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.retrieval.vector_store.chroma_store import ChromaVectorStore
from packages.shared.types import AgentInput


def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    top = set(retrieved_ids[:k])
    return 1.0 if gold_ids & top else 0.0


async def run(args: argparse.Namespace) -> None:
    benchmark = MrTydiRetrievalBenchmark(
        language=args.language,
        split=args.split,
        query_limit=args.query_limit,
        corpus_mode=args.corpus_mode,
        corpus_limit=args.corpus_limit,
        max_corpus_shards=args.max_corpus_shards,
        corpus_id=f"mr-tydi-{args.language}-{args.split}-{args.corpus_mode}",
    ).load()

    coverage = benchmark.gold_coverage()
    print(
        f"Loaded Mr. TyDi [{args.language}/{args.split}]: "
        f"{len(benchmark.chunks)} docs, {len(benchmark.queries)} queries "
        f"(gold doc coverage: {coverage:.1%})"
    )
    if coverage < 1.0 and args.corpus_mode == "gold":
        print(
            "Warning: some gold documents were not found in corpus shards scanned. "
            "Increase --max-corpus-shards or use --corpus-mode gold with more shards."
        )

    persist_dir = Path(args.chroma_dir)
    collection = args.collection_name or f"mrtydi_{args.language}_{args.split}"
    vector_store = ChromaVectorStore(
        collection_name=collection,
        persist_directory=persist_dir,
    )

    if args.reindex or vector_store.count == 0:
        print("Indexing with BGE-M3 into ChromaDB...")
        n = vector_store.index_chunks(benchmark.chunks, reset=args.reindex)
        print(f"Indexed {n} vectors")
    else:
        print(f"Using existing index ({vector_store.count} vectors)")

    context = ExecutionContext()
    context.metadata["vector_store"] = vector_store
    if args.strategy in {"sparse", "hybrid"}:
        sparse_agent = SparseIndexAgent(ToolRegistry())
        sparse_result = await sparse_agent.execute(
            AgentInput(data=benchmark.chunks, parameters={}),
            context,
        )
        if not sparse_result.success:
            raise SystemExit(sparse_result.error)
        context.metadata["sparse_store"] = ElasticsearchSparseStore.from_settings()

    agent = RetrievalAgent.create_with_defaults()
    extra: dict = {}
    if args.dense_backend:
        extra["dense_backend"] = args.dense_backend
    if args.fusion:
        extra["fusion"] = args.fusion
    if args.alpha is not None:
        extra["alpha"] = args.alpha

    hits = {1: 0, 5: 0, 10: 0}
    total = 0

    for query in benchmark.queries:
        gold = benchmark.gold_doc_ids.get(query.id, set())
        if not gold:
            continue
        result = await agent.retrieve(
            query,
            strategy=args.strategy,
            top_k=args.top_k,
            context=context,
            **extra,
        )
        retrieved = [c.id for c in result.chunks]
        for k in hits:
            hits[k] += recall_at_k(retrieved, gold, k)
        total += 1

        if args.verbose and total <= args.print_n:
            print(f"\nQ: {query.text[:80]}...")
            print(f"  Gold: {list(gold)[:3]}  Top: {retrieved[:3]}")

    print("\n" + "=" * 60)
    print(f"Language: {args.language}  Split: {args.split}  Strategy: {args.strategy}")
    print(f"Corpus mode: {args.corpus_mode}  Embedding: BAAI/bge-m3  Chroma: {persist_dir}")
    if extra:
        print(f"Extra: {extra}")
    for k in sorted(hits):
        print(f"Recall@{k}: {hits[k] / total:.4f}  ({hits[k]}/{total})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mr. TyDi + BGE-M3 retrieval benchmark")
    parser.add_argument(
        "--language",
        default="english",
        choices=MR_TYDI_LANGUAGES,
        help="Mr. TyDi language (use bengali/telugu for Indic; Hindi not in Mr. TyDi)",
    )
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--query-limit", type=int, default=50)
    parser.add_argument(
        "--corpus-mode",
        default="train_passages",
        choices=["train_passages", "gold", "limit"],
        help="train_passages=fast (split train); gold=dev qrels; limit=first N corpus docs",
    )
    parser.add_argument("--corpus-limit", type=int, default=5000)
    parser.add_argument("--max-corpus-shards", type=int, default=5)
    parser.add_argument("--strategy", default="dense_bge_m3")
    parser.add_argument("--dense-backend", default="bge_m3")
    parser.add_argument("--fusion", default=None, choices=["alpha", "rrf"])
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--chroma-dir", default=".chroma/mrtydi")
    parser.add_argument("--collection-name", default=None)
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--print-n", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
