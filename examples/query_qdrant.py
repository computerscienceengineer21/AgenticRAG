"""
Example: Query Qdrant Vector Store
===================================

This example demonstrates how to query the Qdrant vector store
after ingestion.

Prerequisites:
    1. Run ingestion first: python examples/ingest_with_bge_qdrant.py
    2. Qdrant server running: docker run -p 6333:6333 qdrant/qdrant

Usage:
    python examples/query_qdrant.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


def main():
    """Query the Qdrant vector store."""
    
    # Configuration
    qdrant_url = "http://localhost:6333"
    collection_name = "my_documents"
    embedding_model = "BAAI/bge-m3"
    
    # Initialize Qdrant client
    print("Connecting to Qdrant...")
    client = QdrantClient(url=qdrant_url)
    
    # Check collection info
    try:
        collection_info = client.get_collection(collection_name)
        print(f"\nCollection: {collection_name}")
        print(f"  Vectors: {collection_info.points_count}")
        print(f"  Dimension: {collection_info.config.params.vectors.size}")
        print(f"  Distance: {collection_info.config.params.vectors.distance}")
    except Exception as e:
        print(f"Error: Collection '{collection_name}' not found.")
        print(f"Please run ingestion first: python examples/ingest_with_bge_qdrant.py")
        return
    
    # Load embedding model
    print(f"\nLoading embedding model: {embedding_model}")
    model = SentenceTransformer(embedding_model, trust_remote_code=True)
    
    # Example queries
    queries = [
        "What is the tax rate?",
        "Tell me about income tax",
        "What are the deductions available?",
    ]
    
    print("\n" + "="*60)
    print("Running Queries")
    print("="*60)
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        
        # Generate query embedding
        query_vector = model.encode(query, normalize_embeddings=True).tolist()
        
        # Search in Qdrant
        results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=3,
        )
        
        # Display results
        for i, result in enumerate(results, 1):
            print(f"\nResult {i} (score: {result.score:.4f}):")
            print(f"  Chunk ID: {result.payload['chunk_id']}")
            print(f"  Document ID: {result.payload['document_id']}")
            print(f"  Content: {result.payload['content'][:200]}...")
    
    print("\n" + "="*60)
    print("✓ Query complete!")


if __name__ == "__main__":
    main()
