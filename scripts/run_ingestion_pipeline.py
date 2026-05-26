"""Run orchestrator-driven ingestion and print summary."""

import asyncio
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentic_rag.ingestion import DocumentIngestionPipeline, IngestionConfig


# ── Printers ──────────────────────────────────────────────────────────────────

def sep(char="=", width=64):
    print(char * width)

def section(title: str):
    print()
    sep()
    print(f"  {title}")
    sep()

def print_stats(result):
    section("Pipeline Summary")
    print(f"\n  PDFs processed      : {result.stats['num_pdfs']}")
    print(f"  Documents parsed    : {result.stats['num_documents']}")
    print(f"  Chunks created      : {result.stats['num_chunks']}")
    if result.metadata:
        print(f"  Metadata keys       : {', '.join(result.metadata.keys())}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

async def run(pdf_paths, config: IngestionConfig):
    section(f"Orchestrator Ingestion ({len(pdf_paths)} file(s))")
    for p in pdf_paths:
        print(f"  • {p}")

    pipeline = DocumentIngestionPipeline(config)
    result = await pipeline.run(pdf_paths)
    print_stats(result)


def main():
    parser = argparse.ArgumentParser(
        description="Run the full ingestion pipeline on PDF files."
    )
    parser.add_argument("pdfs", nargs="+", help="One or more PDF file paths")
    parser.add_argument("--chunk-size",        type=int,  default=300)
    parser.add_argument("--overlap",           type=int,  default=50)
    parser.add_argument("--device",            default="cpu")
    parser.add_argument("--qdrant-url",        default="http://localhost:6333")
    parser.add_argument("--qdrant-collection", default="documents")
    parser.add_argument("--batch-size",        type=int,  default=16)
    parser.add_argument("--in-memory",         action="store_true", 
                       help="Use in-memory Qdrant (no server needed)")
    args = parser.parse_args()

    for p in args.pdfs:
        if not os.path.isfile(p):
            print(f"Error: file not found — {p}", file=sys.stderr)
            sys.exit(1)

    config = IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        device=args.device,
        qdrant_url=args.qdrant_url,
        qdrant_collection=args.qdrant_collection,
        batch_size=args.batch_size,
        use_in_memory=args.in_memory,
    )

    asyncio.run(run(args.pdfs, config))


if __name__ == "__main__":
    main()
