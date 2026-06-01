"""
Test script for query transformation flow with decision tree logic.

Tests the complete flow:
1. Orchestration planner generates query transform decisions via LLM
2. Decision tree executor builds tool configuration
3. QueryTransformAgent executes tools based on configuration
"""

import asyncio
from uuid import uuid4
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from packages.orchestration.planner import PlannerAgent
from packages.orchestration.decision_engine import DecisionEngine
from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.decision_tree_executor import QueryTransformDecisionTreeExecutor
from packages.shared.types import Query


async def test_query_transform_flow():
    """Test query transformation with decision tree logic."""
    
    # Test queries with different characteristics
    test_queries = [
        {
            "text": "What is the difference between savings and current account?",
            "query_type": "Comparison",
            "description": "Comparison query - should trigger comparison_query_generation"
        },
        {
            "text": "Tell me about machine learning",
            "query_type": "Conceptual",
            "description": "Broad conceptual query - should trigger semantic_rewrite"
        },
        {
            "text": "What is the capital of France and what is its population?",
            "query_type": "Multi-hop",
            "description": "Multi-hop query - should trigger sub_query_decomposition"
        },
    ]
    
    # Initialize components
    decision_engine = DecisionEngine()
    tool_registry = ToolRegistry()
    planner = PlannerAgent(
        decision_engine=decision_engine,
        tool_registry=tool_registry,
    )
    
    print("=" * 80)
    print("QUERY TRANSFORMATION FLOW TEST")
    print("=" * 80)
    
    for test_case in test_queries:
        print(f"\n{'=' * 80}")
        print(f"TEST: {test_case['description']}")
        print(f"Query: {test_case['text']}")
        print(f"Type: {test_case['query_type']}")
        print(f"{'=' * 80}\n")
        
        # Step 1: Get LLM decisions from orchestration planner
        print("Step 1: Getting LLM decisions from orchestration planner...")
        try:
            strategy = planner.build_retrieval_strategy_with_llm(
                query_text=test_case['text'],
                query_type=test_case['query_type'],
            )
            
            print("\n✓ LLM Strategy Generated:")
            print(f"  Query Type: {strategy['query_type']}")
            print(f"\n  Query Transform Decisions:")
            qt_decisions = strategy['query_transform']
            print(f"    - Is Query Clear: {qt_decisions['is_query_clear']}")
            print(f"    - Ambiguity Type: {qt_decisions['ambiguity_type']}")
            print(f"    - Clarity Transformation: {qt_decisions['clarity_transformation']}")
            print(f"    - Type Transformation: {qt_decisions['type_transformation']}")
            
        except Exception as e:
            print(f"\n✗ Failed to get LLM decisions: {e}")
            continue
        
        # Step 2: Validate decisions
        print("\nStep 2: Validating decisions against flowchart rules...")
        executor = QueryTransformDecisionTreeExecutor()
        is_valid = executor.validate_decisions(qt_decisions)
        
        if is_valid:
            print("✓ Decisions are consistent with flowchart rules")
        else:
            print("✗ Decisions are inconsistent with flowchart rules")
        
        # Step 3: Build tool configuration
        print("\nStep 3: Building tool configuration from decisions...")
        try:
            tool_config = executor.build_tool_config(qt_decisions)
            
            print(f"\n✓ Tool Configuration Built:")
            print(f"  Number of Tools: {len(tool_config.tools)}")
            print(f"  Tool Execution Order:")
            for tool_exec_config in tool_config.tools:
                deps = f" (depends on: {', '.join(tool_exec_config.depends_on)})" if tool_exec_config.depends_on else ""
                print(f"    {tool_exec_config.order}. {tool_exec_config.name}{deps}")
            
        except Exception as e:
            print(f"\n✗ Failed to build tool configuration: {e}")
            continue
        
        # Step 4: Show what would be executed
        print("\nStep 4: Query Transform Execution Plan:")
        print(f"  The QueryTransformAgent would execute these tools:")
        for tool_exec_config in tool_config.tools:
            status = "✓" if tool_exec_config.enabled else "✗"
            print(f"    {status} {tool_exec_config.name}")
            if tool_exec_config.config:
                print(f"       Config: {tool_exec_config.config}")
        
        print(f"\n{'=' * 80}")
        print("TEST COMPLETE")
        print(f"{'=' * 80}\n")


if __name__ == "__main__":
    asyncio.run(test_query_transform_flow())
