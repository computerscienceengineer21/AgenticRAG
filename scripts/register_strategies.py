#!/usr/bin/env python3
"""Script to register all strategies with the strategy registry."""

import structlog

from packages.core.registry import StrategyRegistry
from packages.generation.strategies import (
    CitationGeneration,
    StandardGeneration,
    StructuredGeneration,
)
from packages.ingestion.strategies.chunking import (
    AgenticChunking,
    FixedChunking,
    HierarchicalChunking,
    SemanticChunking,
)
from packages.ingestion.strategies.embedding import (
    BGEEmbedding,
    BGEMultilingualEmbedding,
    NomicEmbedding,
    OpenAIEmbedding,
    QwenEmbedding,
)
from packages.ingestion.strategies.parsing import (
    OCRParser,
    PyPDFParser,
    TikaParser,
    UnstructuredParser,
)

logger = structlog.get_logger(__name__)


def register_all_strategies(registry: StrategyRegistry) -> None:
    """
    Register all available strategies.
    
    Args:
        registry: Strategy registry
    """
    logger.info("registering_strategies")
    
    # Register parsing strategies
    registry.register_strategy("parsing", "pypdf", PyPDFParser)
    registry.register_strategy("parsing", "unstructured", UnstructuredParser)
    registry.register_strategy("parsing", "ocr", OCRParser)
    registry.register_strategy("parsing", "tika", TikaParser)
    
    # Register chunking strategies
    registry.register_strategy("chunking", "fixed", FixedChunking)
    registry.register_strategy("chunking", "semantic", SemanticChunking)
    registry.register_strategy("chunking", "hierarchical", HierarchicalChunking)
    registry.register_strategy("chunking", "agentic", AgenticChunking)
    
    # Register embedding strategies
    registry.register_strategy("embedding", "openai",           OpenAIEmbedding)
    registry.register_strategy("embedding", "bge",              BGEEmbedding)
    registry.register_strategy("embedding", "qwen",             QwenEmbedding)
    registry.register_strategy("embedding", "nomic",            NomicEmbedding)
    registry.register_strategy("embedding", "bge_multilingual", BGEMultilingualEmbedding)
    
    # TODO: Register retrieval strategies
    # TODO: Register reranking strategies
    registry.register_strategy("generation", "standard", StandardGeneration)
    registry.register_strategy("generation", "structured", StructuredGeneration)
    registry.register_strategy("generation", "citation", CitationGeneration)
    # TODO: Register evaluation strategies
    
    logger.info(
        "strategies_registered",
        parsing=len(registry.list_strategies_for_type("parsing")),
        chunking=len(registry.list_strategies_for_type("chunking")),
        embedding=len(registry.list_strategies_for_type("embedding")),
        generation=len(registry.list_strategies_for_type("generation")),
    )


if __name__ == "__main__":
    registry = StrategyRegistry()
    register_all_strategies(registry)
    
    print("\nRegistered Strategies:")
    print("=" * 50)
    
    for strategy_type in registry.list_strategy_types():
        strategies = registry.list_strategies_for_type(strategy_type)
        print(f"\n{strategy_type.upper()}:")
        for strategy_name in strategies:
            print(f"  - {strategy_name}")
