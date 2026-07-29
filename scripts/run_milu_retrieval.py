#!/usr/bin/env python3
"""
Index MILU (ai4bharat/MILU) with BGE-M3 + ChromaDB and run retrieval-only Recall@K.

Requires:
  - pip install FlagEmbedding  (and datasets only for Hugging Face MILU)
  - Full MILU: HF access + export HF_TOKEN=...
  - No HF token: use --data-path with local JSON (see sample_data/milu_sample.json)

Usage:
  python scripts/run_milu_retrieval.py --data-path packages/retrieval/sample_data/milu_sample.json --reindex
  python scripts/run_milu_retrieval.py --language Hindi --limit 50
  python scripts/run_milu_retrieval.py --strategy hybrid --dense-backend bge_m3 --fusion alpha --alpha 0.7
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.ingestion.sparse_index_agent import SparseIndexAgent
from packages.retrieval.milu.loader import MiluDatasetAccessError, MiluRetrievalBenchmark, resolve_hf_token
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.retrieval.vector_store.chroma_store import ChromaVectorStore
from packages.shared.types import AgentInput

DEFAULT_LOCAL_MILU = (
    Path(__file__).resolve().parent.parent / "packages" / "retrieval" / "sample_data" / "milu_sample.json"
)


def recall_at_k(retrieved_ids: list[str], gold_id: str, k: int) -> float:
    return 1.0 if gold_id in retrieved_ids[:k] else 0.0


async def run(args: argparse.Namespace) -> None:
    try:
        corpus_id = (
            f"milu-{Path(args.data_path).stem}"
            if args.data_path
            else f"milu-{args.language.lower()}-{args.split}"
        )
        benchmark = MiluRetrievalBenchmark(
            language=args.language,
            split=args.split,
            limit=args.limit,
            token=args.hf_token,
            data_path=args.data_path,
            corpus_id=corpus_id,
        ).load()
    except MiluDatasetAccessError as exc:
        if args.fallback_local:
            print(str(exc))
            print(f"\nFalling back to local sample: {DEFAULT_LOCAL_MILU}\n")
            args.data_path = DEFAULT_LOCAL_MILU
            benchmark = MiluRetrievalBenchmark(
                language=args.language,
                split=args.split,
                limit=args.limit,
                data_path=args.data_path,
                corpus_id=f"milu-{Path(args.data_path).stem}",
            ).load()
        else:
            raise SystemExit(str(exc)) from exc

    source = args.data_path or f"HuggingFace ai4bharat/MILU ({args.language}/{args.split})"
    print(f"Loaded {len(benchmark.chunks)} chunks, {len(benchmark.queries)} queries from {source}")

    persist_dir = Path(args.chroma_dir)
    collection = args.collection_name or (
        f"milu_local_{Path(args.data_path).stem}"
        if args.data_path
        else f"milu_{args.language}_{args.split}"
    )
    vector_store = ChromaVectorStore(
        collection_name=collection,
        persist_directory=persist_dir,
    )
    if args.reindex or vector_store.count == 0:
        print("Indexing chunks with BGE-M3 into ChromaDB...")
        n = vector_store.index_chunks(benchmark.chunks, reset=args.reindex)
        print(f"Indexed {n} chunks (collection size={vector_store.count})")
    else:
        print(f"Using existing Chroma collection ({vector_store.count} vectors)")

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
    strategy = args.strategy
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
        gold_id = benchmark.gold_chunk_ids[query.id]
        result = await agent.retrieve(
            query,
            strategy=strategy,
            top_k=args.top_k,
            context=context,
            **extra,
        )
        retrieved_ids = [c.id for c in result.chunks]
        for k in hits:
            hits[k] += recall_at_k(retrieved_ids, gold_id, k)
        total += 1

        if args.verbose and total <= args.print_n:
            print(f"\nQ: {query.text[:80]}...")
            print(f"  Gold: {gold_id}  Top: {retrieved_ids[:3]}")

    print("\n" + "=" * 60)
    print(f"Language: {args.language}  Split: {args.split}  Strategy: {strategy}")
    print(f"Embedding: BAAI/bge-m3  Store: Chroma ({persist_dir})")
    if extra:
        print(f"Extra params: {extra}")
    for k in sorted(hits):
        print(f"Recall@{k}: {hits[k] / total:.4f}  ({hits[k]}/{total})")


def main() -> None:
    parser = argparse.ArgumentParser(description="MILU retrieval benchmark with BGE-M3 + Chroma")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Local MILU-style JSON (no HF token). Default with --local-sample.",
    )
    parser.add_argument(
        "--local-sample",
        action="store_true",
        help=f"Use bundled sample: {DEFAULT_LOCAL_MILU.name}",
    )
    parser.add_argument("--language", default="Hindi")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--collection-name", default=None)
    parser.add_argument("--strategy", default="dense_bge_m3", help="dense_bge_m3 | hybrid | dense | sparse")
    parser.add_argument("--dense-backend", default="bge_m3", help="For hybrid: bge_m3 or qdrant")
    parser.add_argument("--fusion", default=None, choices=["alpha", "rrf"])
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--chroma-dir", default=".chroma/milu")
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--hf-token", default=None, help="Override HF token (else CLI login / HF_TOKEN)")
    parser.add_argument(
        "--fallback-local",
        action="store_true",
        help="On gated MILU error, use packages/retrieval/sample_data/milu_sample.json",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--print-n", type=int, default=5)
    args = parser.parse_args()
    if args.local_sample:
        args.data_path = DEFAULT_LOCAL_MILU
    if args.data_path is None and args.limit is None:
        args.limit = 100
    if args.data_path is None and resolve_hf_token(args.hf_token) is None:
        print(
            "Note: MILU on Hugging Face is gated. Without a token, use --local-sample or "
            "--fallback-local, or run: huggingface-cli login\n"
        )
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
