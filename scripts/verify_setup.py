#!/usr/bin/env python3
"""
Verification Script for BGE-M3 + Qdrant Setup
==============================================

This script verifies that all components are properly installed and configured.

Usage:
    python scripts/verify_setup.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    dependencies = {
        "qdrant_client": "Qdrant client",
        "sentence_transformers": "Sentence Transformers",
        "pypdf": "PyPDF",
    }
    
    missing = []
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT INSTALLED")
            missing.append(module)
    
    if missing:
        print(f"\nMissing dependencies: {', '.join(missing)}")
        print("Install with: pip install -e .")
        return False
    
    print("  All dependencies installed!\n")
    return True


def check_qdrant():
    """Check if Qdrant server is running."""
    print("Checking Qdrant server...")
    
    try:
        import requests
        response = requests.get("http://localhost:6333/collections", timeout=5)
        if response.status_code == 200:
            print("  ✓ Qdrant server is running")
            collections = response.json()
            print(f"  ✓ Found {len(collections.get('result', {}).get('collections', []))} collections")
            return True
        else:
            print(f"  ✗ Qdrant server returned status {response.status_code}")
            return False
    except Exception as e:
        print(f"  ✗ Cannot connect to Qdrant: {e}")
        print("\n" + "="*60)
        print("QDRANT NOT RUNNING - How to Start:")
        print("="*60)
        print("\n1. Start Docker Desktop (if not running)")
        print("   - Open Docker Desktop application")
        print("   - Wait for it to fully start")
        print("\n2. Start Qdrant:")
        print("   cd /Users/adwaitdeshpande/Documents/AgenticRAG")
        print("   docker compose up -d qdrant")
        print("\n3. Verify:")
        print("   curl http://localhost:6333/collections")
        print("\nAlternative (without docker-compose):")
        print("   docker run -d --name qdrant -p 6333:6333 qdrant/qdrant")
        print("\nFor detailed instructions, see: START_QDRANT.md")
        print("="*60)
        return False


def check_model():
    """Check if BGE-M3 model can be loaded."""
    print("\nChecking BGE-M3 model...")
    
    try:
        from sentence_transformers import SentenceTransformer
        print("  Loading model (this may take a while on first run)...")
        model = SentenceTransformer("BAAI/bge-m3", trust_remote_code=True)
        print("  ✓ BGE-M3 model loaded successfully")
        
        # Test encoding
        test_text = "This is a test sentence."
        embedding = model.encode(test_text, normalize_embeddings=True)
        print(f"  ✓ Test encoding successful (dimension: {len(embedding)})")
        return True
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        return False


def check_pipeline():
    """Check if the orchestrator ingestion facade can be imported."""
    print("\nChecking ingestion pipeline...")
    
    try:
        from agentic_rag.ingestion import DocumentIngestionPipeline, IngestionConfig
        print("  ✓ Pipeline imports successfully")
        
        # Create a config
        config = IngestionConfig(
            chunk_size=300,
            chunk_overlap=50,
            device="cpu",
            embedding_model="BAAI/bge-m3",
            qdrant_url="http://localhost:6333",
            qdrant_collection="test_collection",
            batch_size=16,
        )
        print("  ✓ Configuration created successfully")
        
        # Create pipeline instance
        pipeline = DocumentIngestionPipeline(config)
        print("  ✓ Orchestrator ingestion facade created successfully")
        return True
    except Exception as e:
        print(f"  ✗ Error with pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification checks."""
    print("="*60)
    print("BGE-M3 + Qdrant Setup Verification")
    print("="*60)
    print()
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Qdrant Server", check_qdrant),
        ("BGE-M3 Model", check_model),
        ("Ingestion Pipeline", check_pipeline),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"\n✗ Unexpected error in {name}: {e}")
            results[name] = False
        print()
    
    # Summary
    print("="*60)
    print("Verification Summary")
    print("="*60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False
    
    print()
    
    if all_passed:
        print("✓ All checks passed! You're ready to use the ingestion pipeline.")
        print("\nNext steps:")
        print("  1. Run ingestion: python scripts/run_ingestion_pipeline.py docs/your-doc.pdf")
        print("  2. Query documents: python examples/query_qdrant.py")
        return 0
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
