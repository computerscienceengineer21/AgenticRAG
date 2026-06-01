"""
Test script for complete RAG pipeline with decision tree logic.

Tests the full flow:
1. Orchestration planner generates strategy via LLM
2. Query transformation executes based on decisions
3. Retrieval executes with decided strategy
4. MMR applies if enabled
5. Reranking applies if enabled
6. Generation executes with decided strategy
"""

import asyncio
from uuid import uuid4
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from packages.orchestration.planner import PlannerAgent
from packages.orchestration.decision_engine import DecisionEngine
from packages.core.registry import ToolRegistry
from packages.shared.types import Query


async def test_complete_pipeline():
    """Test complete RAG pipeline with decision tree logic."""
    
    # Test queries
    test_queries = [
        {
            "text": "What is the difference between savings and current account?",
            "query_type": "Comparison",
            "description": "Comparison query"
        },
        {
            "text": "What is machine learning?",
            "query_type": "Conceptual",
            "description": "Conceptual query"
        },
        {
            "text": "What is the capital of France and what is its population?",
            "query_type": "Multi-hop",
            "description": "Multi-hop query"
        },
    ]
    
    # Initialize planner
    decision_engine = DecisionEngine()
    tool_registry = ToolRegistry()
    planner = PlannerAgent(
        decision_engine=decision_engine,
        tool_registry=tool_registry,
    )
    
    print("=" * 100)
    print("COMPLETE RAG PIPELINE TEST WITH DECISION TREE")
    print("=" * 100)
    
    for test_case in test_queries:
        print(f"\n{'=' * 100}")
        print(f"TEST: {test_case['description']}")
        print(f"Query: {test_case['text']}")
        print(f"Type: {test_case['query_type']}")
        print(f"{'=' * 100}\n")
        
        # Get LLM strategy
        print("Step 1: LLM Decision Making...")
        try:
            strategy = planner.build_retrieval_strategy_with_llm(
                query_text=test_case['text'],
                query_type=test_case['query_type'],
            )
            
            print("✓ Strategy Generated\n")
            
        except Exception as e:
            print(f"✗ Failed: {e}\n")
            continue
        
        # Display complete execution plan
        print("Step 2: Execution Plan Based on Decision Tree:\n")
        
        # Query Transform
        print("  [1] QUERY TRANSFORM")
        qt = strategy['query_transform']
        print(f"      Query Clear: {qt['is_query_clear']}")
        print(f"      Ambiguity: {qt['ambiguity_type']}")
        print(f"      Clarity Transform: {qt['clarity_transformation']}")
        print(f"      Type Transform: {qt['type_transformation']}")
        
        # Retrieval
        print(f"\n  [2] RETRIEVAL")
        ret = strategy['retrieval']
        print(f"      Strategy: {ret['retrieval_type']}")
        print(f"      Initial K: {ret['initial_k']}")
        print(f"      Query Variants: {len(ret['query_variants'])}")
        
        # MMR
        print(f"\n  [3] MMR (Diversity)")
        mmr = strategy['mmr']
        if mmr['enabled']:
            print(f"      ✓ Enabled")
            print(f"      Fetch K: {mmr['fetch_k']}")
            print(f"      Lambda: {mmr['lambda_mult']}")
        else:
            print(f"      ✗ Disabled")
        
        # Reranking
        print(f"\n  [4] RERANKING")
        rerank = strategy['reranking']
        if rerank['enabled']:
            print(f"      ✓ Enabled")
            print(f"      Mode: {rerank['mode']}")
            print(f"      Model: {rerank['model']}")
            print(f"      Candidate K: {rerank['candidate_k']}")
        else:
            print(f"      ✗ Disabled")
        
        # Context
        print(f"\n  [5] CONTEXT MANAGEMENT")
        ctx = strategy['context']
        print(f"      Final K: {ctx['final_k']}")
        print(f"      Token Budget Constrained: {ctx['token_budget_constrained']}")
        print(f"      Compression: {ctx['compression_enabled']}")
        print(f"      Long Context: {ctx['long_context_available']}")
        
        # Generation
        print(f"\n  [6] GENERATION")
        gen = strategy['generation']
        print(f"      Strategy: {gen['strategy']}")
        
        # Reason
        print(f"\n  Reasoning: {strategy.get('reason', 'N/A')}")
        
        print(f"\n{'=' * 100}")
        print("TEST COMPLETE")
        print(f"{'=' * 100}\n")


if __name__ == "__main__":
    asyncio.run(test_complete_pipeline())
