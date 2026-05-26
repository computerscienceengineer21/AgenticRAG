"""
Example: Document Ingestion with BGE-M3 and Qdrant
===================================================

This example demonstrates orchestrator-driven document ingestion.

Prerequisites:
    1. Install dependencies: pip install -e .
    2. Start Qdrant: docker run -p 6333:6333 qdrant/qdrant

Usage:
    python examples/ingest_with_bge_qdrant.py
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_rag.ingestion import DocumentIngestionPipeline, IngestionConfig


async def main():
    """Run the ingestion pipeline with custom configuration."""
    
    # Configure the pipeline
    config = IngestionConfig(
        chunk_size=500,              # Larger chunks for better context
        chunk_overlap=100,           # More overlap for continuity
        device="cpu",                # Use "cuda" if GPU available
        embedding_model="BAAI/bge-m3",
        qdrant_url="http://localhost:6333",
        qdrant_collection="my_documents",
        batch_size=16,               # Increase if using GPU
    )
    
    # Initialize pipeline
    pipeline = DocumentIngestionPipeline(config)
    
    # PDF files to ingest
    pdf_paths = [
        "docs/india-tax-report.pdf",
        # Add more PDFs here
    ]
    
    # Check if files exist
    for path in pdf_paths:
        if not os.path.isfile(path):
            print(f"Error: File not found - {path}")
            return
    
    print("Starting ingestion pipeline...")
    print(f"  PDFs: {len(pdf_paths)}")
    print(f"  Chunk size: {config.chunk_size}")
    print(f"  Embedding model: {config.embedding_model}")
    print("  Path: GlobalOrchestrator -> PlannerAgent -> agents")
    print()
    
    # Run the pipeline
    result = await pipeline.run(pdf_paths)
    
    # Print results
    print("\n" + "="*60)
    print("Ingestion Complete!")
    print("="*60)
    print(f"Documents processed: {result.stats['num_documents']}")
    print(f"Chunks created: {result.stats['num_chunks']}")
    print(f"Metadata keys: {list(result.metadata.keys())}")
    print()

    print("\n✓ Documents successfully ingested through orchestrator path!")


if __name__ == "__main__":
    asyncio.run(main())
