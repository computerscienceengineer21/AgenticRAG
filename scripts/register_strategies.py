#!/usr/bin/env python3
"""Script to register all strategies with the strategy registry."""

import structlog

from packages.core.registry import StrategyRegistry
from packages.generation.strategies import (
    CitationGeneration,
    PresentationGeneration,
    StandardGeneration,
    StructuredGeneration,
)
from packages.ingestion.strategies.chunking import (
    CompositeChunking,
    FixedChunking,
    HierarchicalChunking,
    HtmlAwareChunking,
    LateChunking,
    SemanticChunking,
    StructureAwareChunking,
    TableAwareChunking,
)
from packages.ingestion.strategies.embedding import (
    BGEEmbedding,
    BGEMultilingualEmbedding,
    NomicEmbedding,
    OpenAIEmbedding,
    QwenEmbedding,
)
from packages.retrieval.bootstrap import register_retrieval_strategies
from packages.ingestion.strategies.parsing import (
    CompositePdfMixParser,
    HtmlParser,
    JsonParser,
    MarkerTxtParser,
    PandasParser,
    PdfPlumberParser,
    PyMuPDFParser,
    PyTesseractParser,
    SarvamVisionParser,
    TextParser,
    TikaParser,
    UnstructuredFastParser,
    UnstructuredHiResParser,
    UnstructuredParser,
)
from packages.retrieval.bootstrap import register_retrieval_strategies
from packages.retrieval.reranking_strategies import (
    CascadingReranking,
    CrossEncoderReranking,
    SingleStageReranking,
)

logger = structlog.get_logger(__name__)


def register_all_strategies(registry: StrategyRegistry) -> None:
    """
    Register all available strategies.

    Args:
        registry: Strategy registry
    """
    logger.info("registering_strategies")

    # Parsing (Mermaid decision tree: Tika, Unstructured, pdfplumber, Marker/txt, pytesseract, Sarvam)
    registry.register_strategy("parsing", "tika_parser", TikaParser)
    registry.register_strategy("parsing", "unstructured_fast", UnstructuredFastParser)
    registry.register_strategy("parsing", "unstructured", UnstructuredParser)
    registry.register_strategy("parsing", "unstructured_hi_res", UnstructuredHiResParser)
    registry.register_strategy("parsing", "pdfplumber", PdfPlumberParser)
    registry.register_strategy("parsing", "pymupdf", PyMuPDFParser)
    registry.register_strategy("parsing", "marker_txt", MarkerTxtParser)
    registry.register_strategy("parsing", "html_parser", HtmlParser)
    registry.register_strategy("parsing", "pytesseract", PyTesseractParser)
    registry.register_strategy("parsing", "sarvam_vision", SarvamVisionParser)
    registry.register_strategy("parsing", "composite_pdf_mix", CompositePdfMixParser)
    registry.register_strategy("parsing", "text_parser", TextParser)
    registry.register_strategy("parsing", "json_parser", JsonParser)
    registry.register_strategy("parsing", "pandas_parser", PandasParser)

    # Register chunking strategies
    registry.register_strategy("chunking", "fixed", FixedChunking)
    registry.register_strategy("chunking", "semantic", SemanticChunking)
    registry.register_strategy("chunking", "hierarchical", HierarchicalChunking)
    registry.register_strategy("chunking", "late_chunking", LateChunking)
    registry.register_strategy("chunking", "structure_aware", StructureAwareChunking)
    registry.register_strategy("chunking", "html_aware", HtmlAwareChunking)
    registry.register_strategy("chunking", "table_aware", TableAwareChunking)
    registry.register_strategy("chunking", "composite", CompositeChunking)

    # Register embedding strategies
    registry.register_strategy("embedding", "openai",           OpenAIEmbedding)
    registry.register_strategy("embedding", "bge",              BGEEmbedding)
    registry.register_strategy("embedding", "qwen",             QwenEmbedding)
    registry.register_strategy("embedding", "nomic",            NomicEmbedding)
    registry.register_strategy("embedding", "bge_multilingual", BGEMultilingualEmbedding)

    register_retrieval_strategies(registry)
    registry.register_strategy("reranking", "single", SingleStageReranking)
    registry.register_strategy("reranking", "cascading", CascadingReranking)
    registry.register_strategy("reranking", "cross_encoder", CrossEncoderReranking)
    registry.register_strategy("generation", "standard", StandardGeneration)
    registry.register_strategy("generation", "structured", StructuredGeneration)
    registry.register_strategy("generation", "citation", CitationGeneration)
    registry.register_strategy("generation", "presentation", PresentationGeneration)
    # TODO: Register evaluation strategies

    logger.info(
        "strategies_registered",
        parsing=len(registry.list_strategies_for_type("parsing")),
        chunking=len(registry.list_strategies_for_type("chunking")),
        embedding=len(registry.list_strategies_for_type("embedding")),
        retrieval=len(registry.list_strategies_for_type("retrieval")),
        reranking=len(registry.list_strategies_for_type("reranking")),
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
