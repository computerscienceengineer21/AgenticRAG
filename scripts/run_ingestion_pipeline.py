"""
run_ingestion_pipeline.py
=========================

Runs the full ingestion pipeline on one or more PDF files and prints
a detailed summary of every stage.

Usage:
    python scripts/run_ingestion_pipeline.py <pdf1> [pdf2] [pdf3] [options]

Options:
    --chunk-size        INT   Characters per chunk          (default: 300)
    --overlap           INT   Overlap chars between chunks  (default: 50)
    --device            STR   cpu | cuda | mps              (default: cpu)
    --qdrant-url        STR   Qdrant server URL             (default: http://localhost:6333)
    --qdrant-collection STR   Qdrant collection name        (default: documents)
    --batch-size        INT   Embedding batch size          (default: 16)
    --in-memory               Use in-memory Qdrant (no server needed)

Example:
    # With Qdrant server
    python scripts/run_ingestion_pipeline.py docs/doc1.pdf docs/doc2.pdf --chunk-size 300
    
    # Without Qdrant server (in-memory mode)
    python scripts/run_ingestion_pipeline.py docs/doc1.pdf --in-memory
"""

import asyncio
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from packages.observability.decorators import trace_agent, trace_ingestion
from agentic_rag.ingestion import DocumentIngestionPipeline, IngestionConfig, IngestionResult


# ── Printers ──────────────────────────────────────────────────────────────────

def sep(char="=", width=64):
    print(char * width)

def section(title: str):
    print()
    sep()
    print(f"  {title}")
    sep()

def print_documents(documents):
    for doc in documents:
        print(f"\n  [Document]")
        print(f"    id      : {doc.id}")
        print(f"    pages   : {doc.metadata.get('num_pages', '?')}")
        print(f"    title   : {doc.metadata.get('title') or '(none)'}")
        print(f"    length  : {len(doc.content)} chars")
        print(f"    preview : {doc.content[:120].replace(chr(10), ' ')}...")

def print_chunks(chunks, show_embeddings=False):
    for chunk in chunks:
        print(f"\n  {'─'*60}")
        print(f"  Chunk #{chunk.chunk_index:>3}  |  {chunk.id}")
        print(f"  chars   : {chunk.metadata.get('char_start')}–{chunk.metadata.get('char_end')}")
        print(f"  content : {chunk.content[:200].replace(chr(10), ' ')}")
        if show_embeddings and chunk.embedding:
            vec = chunk.embedding
            head = ", ".join(f"{v:.5f}" for v in vec[:6])
            tail = ", ".join(f"{v:.5f}" for v in vec[-3:])
            print(f"  embed   : [{head} ... {tail}]  (dim={len(vec)})")

def print_stats(result):
    section("Pipeline Summary")
    print(f"\n  PDFs processed      : {result.stats['num_pdfs']}")
    print(f"  Documents parsed    : {result.stats['num_documents']}")
    print(f"  Chunks created      : {result.stats['num_chunks']}")
    print(f"  Chunks embedded     : {len(result.embedded_chunks)}")
    print(f"  Embedding dim       : {result.stats['embedding_dim']}")
    print(f"  Detected language   : {result.detected_language}")
    print(f"  Embedding model     : {result.embedding_model_used}")
    print(f"  Vector store        : Qdrant")
    print(f"  Qdrant URL          : {result.vector_store_url}")
    print(f"  Collection          : {result.vector_store_collection}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

async def run(pdf_paths, config: IngestionConfig):
    # ── Step 1: Parse ─────────────────────────────────────────────────────────
    section(f"Step 1 · Parsing  ({len(pdf_paths)} PDF(s))")
    for p in pdf_paths:
        print(f"  • {p}")

    pipeline = DocumentIngestionPipeline(config)

    # Run parse + chunk manually first so we can print intermediate results,
    # then call pipeline.run() for the full flow.
    ctx_preview = __import__(
        "packages.core.context", fromlist=["ExecutionContext"]
    ).ExecutionContext()

    docs = await pipeline._parse(pdf_paths, ctx_preview)
    print_documents(docs)

    # ── Step 2: Chunk ─────────────────────────────────────────────────────────
    section(f"Step 2 · Chunking  (size={config.chunk_size}, overlap={config.chunk_overlap})")
    chunks = await pipeline._chunk(docs, ctx_preview)
    print(f"\n  Total chunks: {len(chunks)}")
    print_chunks(chunks, show_embeddings=False)

    # ── Step 3: Language Detection ────────────────────────────────────────────
    section("Step 3 · Language Detection")
    language = pipeline.language_detector.detect_language(chunks)
    print(f"\n  Detected language    : {language}")
    print(f"  Embedding model      : {config.embedding_model}")

    # ── Step 4: Embedding (BGE-M3) ────────────────────────────────────────────
    section(f"Step 4 · Embedding  [{config.embedding_model}]")
    print(f"\n  Loading model — first run will download weights...")
    chunks = await pipeline._embed(chunks, ctx_preview)
    print(f"\n  Done. All chunks with embeddings:")
    print_chunks(chunks, show_embeddings=True)

    # ── Step 5: Store in Qdrant ───────────────────────────────────────────────
    section(f"Step 5 · Store in Qdrant")
    print(f"\n  URL        : {config.qdrant_url}")
    print(f"  Collection : {config.qdrant_collection}")
    await pipeline._store(chunks)
    print(f"\n  Stored {pipeline.vector_store.total_chunks} chunks in Qdrant.")

    # ── Summary ───────────────────────────────────────────────────────────────
    result = IngestionResult(
        pdf_paths=pdf_paths,
        documents=docs,
        chunks=chunks,
        embedded_chunks=[c for c in chunks if c.embedding],
        detected_language=language,
        embedding_model_used=config.embedding_model,
        vector_store_url=config.qdrant_url,
        vector_store_collection=config.qdrant_collection,
        stats={
            "num_pdfs":      len(pdf_paths),
            "num_documents": len(docs),
            "num_chunks":    len(chunks),
            "embedding_dim": len(chunks[0].embedding) if chunks and chunks[0].embedding else 0,
        },
    )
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
