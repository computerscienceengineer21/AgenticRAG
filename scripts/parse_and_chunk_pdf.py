"""
Script: parse_and_chunk_pdf.py

Parses a PDF  →  chunks it  →  embeds each chunk with Nomic, then prints
everything to the console.

Usage:
    python scripts/parse_and_chunk_pdf.py <path_to_pdf> [options]

Options:
    --chunk-size  INT   Characters per chunk          (default: 300)
    --overlap     INT   Overlap chars between chunks  (default: 50)
    --model       STR   Nomic HF model id             (default: nomic-ai/nomic-embed-text-v1.5)
    --device      STR   cpu | cuda | mps              (default: cpu)
    --no-embed        Skip embedding step (parse + chunk only)

Example:
    python scripts/parse_and_chunk_pdf.py docs/india-tax-report.pdf --chunk-size 300 --overlap 50
"""

import asyncio
import argparse
import sys
import os

# Ensure project root is on sys.path when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.shared.types import Document
from packages.ingestion.parsing_agent import ParsingAgent
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.strategies.parsing import PyPDFParser
from packages.ingestion.strategies.chunking import FixedChunking
from packages.ingestion.strategies.embedding import NomicEmbedding


# ── Agent factory ────────────────────────────────────────────────────────────

def build_agents():
    """Wire up all three agents with their concrete strategies."""
    strategy_registry = StrategyRegistry()
    tool_registry = ToolRegistry()

    strategy_registry.register_strategy("parsing",   "pypdf",  PyPDFParser)
    strategy_registry.register_strategy("chunking",  "fixed",  FixedChunking)
    strategy_registry.register_strategy("embedding", "nomic",  NomicEmbedding)

    return (
        ParsingAgent(strategy_registry=strategy_registry, tool_registry=tool_registry),
        ChunkingAgent(strategy_registry=strategy_registry, tool_registry=tool_registry),
        EmbeddingAgent(strategy_registry=strategy_registry, tool_registry=tool_registry),
    )


# ── Pretty printers ──────────────────────────────────────────────────────────

def print_section(title: str) -> None:
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")


def print_chunk(chunk, show_embedding: bool = True) -> None:
    print(f"\n{'─'*62}")
    print(f"  Chunk #{chunk.chunk_index:>3}  │  {chunk.id}")
    print(f"  chars : {chunk.metadata.get('char_start')}–{chunk.metadata.get('char_end')}")
    print(f"  text  :\n{chunk.content}")

    if show_embedding and chunk.embedding:
        vec = chunk.embedding
        # Print first 8 and last 4 values so the output stays readable
        preview = vec[:8]
        tail    = vec[-4:]
        preview_str = ", ".join(f"{v:.6f}" for v in preview)
        tail_str    = ", ".join(f"{v:.6f}" for v in tail)
        print(f"\n  embedding ({len(vec)}-dim):")
        print(f"    [{preview_str}, ..., {tail_str}]")


# ── Main pipeline ────────────────────────────────────────────────────────────

async def run(pdf_path: str, chunk_size: int, overlap: int,
              model: str, device: str, skip_embed: bool) -> None:

    context = ExecutionContext()
    parsing_agent, chunking_agent, embedding_agent = build_agents()

    # ── 1. Parse ─────────────────────────────────────────────────────────────
    print_section(f"Step 1 · Parsing  →  {pdf_path}")

    seed_documents = [Document(id=os.path.basename(pdf_path), content="", source=pdf_path)]
    documents = await parsing_agent.parse(
        documents=seed_documents,
        strategy="pypdf",
        context=context,
    )

    for doc in documents:
        print(f"\n  [Document]  id     = {doc.id}")
        print(f"              pages  = {doc.metadata.get('num_pages', '?')}")
        print(f"              title  = {doc.metadata.get('title') or '(none)'}")
        print(f"              length = {len(doc.content)} chars")

    # ── 2. Chunk ──────────────────────────────────────────────────────────────
    print_section(f"Step 2 · Chunking  (size={chunk_size}, overlap={overlap})")

    chunks = await chunking_agent.chunk(
        documents=documents,
        strategy="fixed",
        chunk_size=chunk_size,
        context=context,
    )

    print(f"\n  Total chunks: {len(chunks)}")
    for chunk in chunks:
        print_chunk(chunk, show_embedding=False)

    if skip_embed:
        print("\n  (embedding skipped via --no-embed)\n")
        return

    # ── 3. Embed ──────────────────────────────────────────────────────────────
    print_section(f"Step 3 · Embedding  (model={model}, device={device})")
    print(f"\n  Loading model — this may take a moment on first run...")

    # Pass model_name and device through parameters so NomicEmbedding.__init__
    # picks them up from its config dict.
    from packages.shared.types import AgentInput
    embed_input = AgentInput(
        data=chunks,
        parameters={
            "strategy":   "nomic",
            "model_name": model,
            "device":     device,
        },
    )
    embed_result = await embedding_agent.execute(embed_input, context)
    if not embed_result.success:
        print(f"\n  ERROR: {embed_result.error}", file=sys.stderr)
        sys.exit(1)
    embedded_chunks = embed_result.data

    print(f"\n  Embedded {len(embedded_chunks)} chunks  "
          f"→  {len(embedded_chunks[0].embedding)}-dim vectors\n")

    for chunk in embedded_chunks:
        print_chunk(chunk, show_embedding=True)

    print_section(f"Done  ·  {len(embedded_chunks)} chunks embedded")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Parse a PDF, chunk it, embed with Nomic, and print results."
    )
    parser.add_argument("pdf",           help="Path to the PDF file")
    parser.add_argument("--chunk-size",  type=int,  default=300,
                        help="Characters per chunk (default: 300)")
    parser.add_argument("--overlap",     type=int,  default=50,
                        help="Overlap between chunks in chars (default: 50)")
    parser.add_argument("--model",       default="nomic-ai/nomic-embed-text-v1.5",
                        help="Nomic HuggingFace model id")
    parser.add_argument("--device",      default="cpu",
                        help="Inference device: cpu | cuda | mps (default: cpu)")
    parser.add_argument("--no-embed",    action="store_true",
                        help="Skip the embedding step")
    args = parser.parse_args()

    if not os.path.isfile(args.pdf):
        print(f"Error: file not found — {args.pdf}", file=sys.stderr)
        sys.exit(1)

    asyncio.run(run(
        pdf_path=args.pdf,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        model=args.model,
        device=args.device,
        skip_embed=args.no_embed,
    ))


if __name__ == "__main__":
    main()
