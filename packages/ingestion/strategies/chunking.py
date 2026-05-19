"""Chunking strategy implementations using LlamaIndex."""

from abc import abstractmethod
from typing import Dict, List, Any
import os
import structlog

from llama_index.core.schema import Document as LlamaDocument, TextNode
from llama_index.core.node_parser import (
    SentenceSplitter,
    SemanticSplitterNodeParser,
    HierarchicalNodeParser,
    MarkdownNodeParser,
    get_leaf_nodes,
)
from llama_index.embeddings.ollama import OllamaEmbedding

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import Chunk, Document

logger = structlog.get_logger(__name__)


class ChunkingStrategy(Strategy[List[Document], List[Chunk]]):
    """
    Abstract base class for chunking strategies.
    
    Chunkers split documents into smaller pieces for embedding and retrieval.
    """

    @abstractmethod
    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """
        Chunk documents.
        
        Args:
            input_data: Documents to chunk
            context: Execution context
            
        Returns:
            List of chunks
        """
        raise NotImplementedError


class FixedChunking(ChunkingStrategy):
    """
    Fixed-size chunking strategy using LlamaIndex SentenceSplitter.

    Splits each document's text into chunks of `chunk_size` characters
    with `overlap` characters of context carried over between chunks.
    Uses LlamaIndex's SentenceSplitter which respects sentence boundaries.

    Suitable for:
    - Simple use cases
    - Low entropy narrative documents
    - Consistent chunk sizes
    - Fast processing
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize fixed chunking."""
        super().__init__(name="fixed", config=config)
        self.chunk_size: int = int(config.get("chunk_size", 512))
        self.overlap: int = int(config.get("overlap", 50))
        
        # Initialize LlamaIndex SentenceSplitter
        self.splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            paragraph_separator="\n\n",
            secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
        )
        
        logger.info(
            "fixed_chunking_initialized",
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents with fixed size using LlamaIndex."""
        chunks = []
        
        for doc in input_data:
            # Convert to LlamaIndex Document
            llama_doc = LlamaDocument(
                text=doc.content,
                metadata=doc.metadata,
                id_=doc.id,
            )
            
            # Use LlamaIndex built-in splitter
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = Chunk(
                    id=node.node_id,
                    content=node.text,
                    document_id=doc.id,
                    chunk_index=idx,
                    metadata={
                        **node.metadata,
                        "chunk_type": "fixed_size",
                        "chunk_strategy": "fixed",
                        "chunk_size": self.chunk_size,
                        "overlap": self.overlap,
                    },
                )
                chunks.append(chunk)
        
        logger.info("fixed_chunking_completed", num_chunks=len(chunks))
        return chunks


class SemanticChunking(ChunkingStrategy):
    """
    Semantic chunking strategy using LlamaIndex SemanticSplitterNodeParser.
    
    Splits documents based on semantic boundaries using embeddings.
    Uses LlamaIndex's SemanticSplitterNodeParser which detects topic shifts.
    
    Suitable for:
    - High entropy narrative documents
    - Preserving context
    - Natural boundaries
    - Better retrieval quality
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize semantic chunking."""
        super().__init__(name="semantic", config=config)
        self.similarity_threshold = config.get("similarity_threshold", 0.7)
        self.buffer_size = config.get("buffer_size", 1)
        self.breakpoint_percentile = config.get("breakpoint_percentile", 95)
        
        # Initialize Ollama embedding model
        ollama_base_url = config.get(
            "ollama_base_url",
            os.getenv("OLLAMA_BASE_URL", "https://ollama.icicilabs.com")
        )
        ollama_embedding_model = config.get(
            "ollama_embedding_model",
            os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
        )
        
        self.embed_model = OllamaEmbedding(
            model_name=ollama_embedding_model,
            base_url=ollama_base_url,
        )
        
        # Initialize LlamaIndex SemanticSplitter
        self.splitter = SemanticSplitterNodeParser(
            buffer_size=self.buffer_size,
            embed_model=self.embed_model,
            breakpoint_percentile_threshold=self.breakpoint_percentile,
        )
        
        logger.info(
            "semantic_chunking_initialized",
            buffer_size=self.buffer_size,
            breakpoint_percentile=self.breakpoint_percentile,
            ollama_base_url=ollama_base_url,
            embedding_model=ollama_embedding_model,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents semantically using LlamaIndex."""
        chunks = []
        
        for doc in input_data:
            # Convert to LlamaIndex Document
            llama_doc = LlamaDocument(
                text=doc.content,
                metadata=doc.metadata,
                id_=doc.id,
            )
            
            # Use LlamaIndex semantic splitter
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = Chunk(
                    id=node.node_id,
                    content=node.text,
                    document_id=doc.id,
                    chunk_index=idx,
                    metadata={
                        **node.metadata,
                        "chunk_type": "semantic",
                        "chunk_strategy": "semantic",
                        "buffer_size": self.buffer_size,
                    },
                )
                chunks.append(chunk)
        
        logger.info("semantic_chunking_completed", num_chunks=len(chunks))
        return chunks


class HierarchicalChunking(ChunkingStrategy):
    """
    Hierarchical chunking strategy using LlamaIndex HierarchicalNodeParser.
    
    Creates multi-level chunks (parent-child relationships).
    Uses LlamaIndex's HierarchicalNodeParser for automatic hierarchy creation.
    
    Suitable for:
    - Semi-structured documents
    - Structured documents
    - Multi-level retrieval
    - Context preservation with AutoMergingRetriever
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize hierarchical chunking."""
        super().__init__(name="hierarchical", config=config)
        self.levels = config.get("levels", ["section", "paragraph"])
        self.chunk_sizes = config.get("chunk_sizes", [2048, 512, 128])
        self.chunk_overlap = config.get("chunk_overlap", 20)
        
        # Initialize LlamaIndex HierarchicalNodeParser
        self.parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=self.chunk_sizes,
            chunk_overlap=self.chunk_overlap,
        )
        
        logger.info(
            "hierarchical_chunking_initialized",
            chunk_sizes=self.chunk_sizes,
            chunk_overlap=self.chunk_overlap,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents hierarchically using LlamaIndex."""
        chunks = []
        
        for doc in input_data:
            # Convert to LlamaIndex Document
            llama_doc = LlamaDocument(
                text=doc.content,
                metadata=doc.metadata,
                id_=doc.id,
            )
            
            # Use LlamaIndex hierarchical parser
            all_nodes = self.parser.get_nodes_from_documents([llama_doc])
            
            # Get leaf nodes (these will be indexed)
            leaf_nodes = get_leaf_nodes(all_nodes)
            
            # Convert all nodes to Chunks (including parents for context)
            for idx, node in enumerate(all_nodes):
                is_leaf = node in leaf_nodes
                
                chunk = Chunk(
                    id=node.node_id,
                    content=node.text,
                    document_id=doc.id,
                    chunk_index=idx,
                    metadata={
                        **node.metadata,
                        "chunk_type": "hierarchical_leaf" if is_leaf else "hierarchical_parent",
                        "chunk_strategy": "hierarchical",
                        "should_index": is_leaf,
                        "has_parent": "parent" in node.relationships,
                        "has_children": "child" in node.relationships,
                        "parent_id": node.parent_node.node_id if hasattr(node, "parent_node") and node.parent_node else None,
                    },
                )
                chunks.append(chunk)
        
        logger.info(
            "hierarchical_chunking_completed",
            num_chunks=len(chunks),
            num_leaf_chunks=len([c for c in chunks if c.metadata.get("should_index")]),
        )
        return chunks


class LateChunking(ChunkingStrategy):
    """
    Late chunking strategy using LlamaIndex SentenceSplitter with paragraph awareness.
    
    Splits documents at natural breaks (paragraphs, sections).
    Uses LlamaIndex's SentenceSplitter with custom separators.
    
    Suitable for:
    - Medium entropy narrative documents
    - Documents with clear section structure
    - Chapter-aware splitting
    - Natural breaks preservation
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize late chunking."""
        super().__init__(name="late_chunking", config=config)
        self.chunk_size = config.get("chunk_size", 1024)
        self.overlap = config.get("overlap", 50)
        
        # Initialize LlamaIndex SentenceSplitter with paragraph awareness
        self.splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            paragraph_separator="\n\n\n",  # Triple newline for section breaks
            secondary_chunking_regex="\n\n",  # Double newline for paragraphs
        )
        
        logger.info(
            "late_chunking_initialized",
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents with late chunking using LlamaIndex."""
        chunks = []
        
        for doc in input_data:
            # Convert to LlamaIndex Document
            llama_doc = LlamaDocument(
                text=doc.content,
                metadata=doc.metadata,
                id_=doc.id,
            )
            
            # Use LlamaIndex splitter with paragraph awareness
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = Chunk(
                    id=node.node_id,
                    content=node.text,
                    document_id=doc.id,
                    chunk_index=idx,
                    metadata={
                        **node.metadata,
                        "chunk_type": "late_chunking",
                        "chunk_strategy": "late_chunking",
                        "chunk_size": self.chunk_size,
                    },
                )
                chunks.append(chunk)
        
        logger.info("late_chunking_completed", num_chunks=len(chunks))
        return chunks


class StructureAwareChunking(ChunkingStrategy):
    """
    Structure-aware chunking strategy using LlamaIndex MarkdownNodeParser.
    
    Preserves document structure (tables, lists, code blocks).
    Uses LlamaIndex's MarkdownNodeParser for structure preservation.
    
    Suitable for:
    - Structured documents with tables
    - Financial statements
    - Documents with formatted content
    - Preserving table context
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize structure-aware chunking."""
        super().__init__(name="structure_aware", config=config)
        self.chunk_size = config.get("chunk_size", 1024)
        self.overlap = config.get("overlap", 50)
        
        # Initialize LlamaIndex MarkdownNodeParser
        self.markdown_parser = MarkdownNodeParser()
        
        # Fallback to sentence splitter for non-markdown
        self.fallback_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
        )
        
        logger.info("structure_aware_chunking_initialized")

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents with structure awareness using LlamaIndex."""
        chunks = []
        
        for doc in input_data:
            # Convert to LlamaIndex Document
            llama_doc = LlamaDocument(
                text=doc.content,
                metadata=doc.metadata,
                id_=doc.id,
            )
            
            # Try markdown parser first (works well with tables)
            try:
                nodes = self.markdown_parser.get_nodes_from_documents([llama_doc])
                if len(nodes) < 2:
                    # Fallback if markdown parser didn't work well
                    nodes = self.fallback_splitter.get_nodes_from_documents([llama_doc])
            except Exception as e:
                logger.warning("markdown_parser_failed", error=str(e))
                nodes = self.fallback_splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                # Detect if chunk contains table-like content
                has_numbers = sum(c.isdigit() for c in node.text) > 20
                has_structure = '\t' in node.text or '|' in node.text
                
                chunk = Chunk(
                    id=node.node_id,
                    content=node.text,
                    document_id=doc.id,
                    chunk_index=idx,
                    metadata={
                        **node.metadata,
                        "chunk_type": "structure_aware",
                        "chunk_strategy": "structure_aware",
                        "is_structured": True,
                        "likely_table": has_numbers and has_structure,
                    },
                )
                chunks.append(chunk)
        
        logger.info("structure_aware_chunking_completed", num_chunks=len(chunks))
        return chunks
