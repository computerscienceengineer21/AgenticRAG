"""Chunking strategy implementations using LlamaIndex."""

from abc import abstractmethod
from typing import Dict, List, Any
import os
import structlog

from llama_index.core.schema import Document as LlamaDocument, TextNode, NodeRelationship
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
from packages.ingestion.utils.html_extraction import (
    extract_links_from_markdown,
    primary_source_url,
    split_markdown_sections,
)
from packages.ingestion.utils.locators import (
    enrich_chunk_locators,
    slim_metadata_for_llama,
    slim_metadata_for_storage,
)
from packages.shared.types import Chunk, Document

logger = structlog.get_logger(__name__)


def _to_llama_document(doc: Document) -> LlamaDocument:
    """Convert to LlamaIndex document without document-level metadata blobs."""
    return LlamaDocument(
        text=doc.content,
        metadata=slim_metadata_for_llama(doc.metadata),
        id_=doc.id,
    )


def _make_chunk(
    doc: Document,
    node: TextNode,
    chunk_index: int,
    extra_metadata: Dict[str, Any],
) -> Chunk:
    """Build a Chunk with page/line/char locators and source metadata."""
    char_start = getattr(node, "start_char_idx", None)
    char_end = getattr(node, "end_char_idx", None)
    base_metadata = {
        **slim_metadata_for_llama(doc.metadata),
        **slim_metadata_for_llama(node.metadata),
        **extra_metadata,
    }
    metadata = slim_metadata_for_storage(
        enrich_chunk_locators(
            doc,
            char_start,
            char_end,
            base_metadata,
            chunk_text=node.text or "",
        )
    )
    if doc.source:
        metadata.setdefault("source", doc.source)
    if doc.metadata.get("filename"):
        metadata.setdefault("filename", doc.metadata.get("filename"))

    return Chunk(
        id=node.node_id,
        content=node.text,
        document_id=doc.id,
        chunk_index=chunk_index,
        metadata=metadata,
    )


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


def _to_llama_document(doc: Document) -> LlamaDocument:
    """Keep source metadata off parser inputs to avoid metadata-size chunking failures."""
    return LlamaDocument(
        text=doc.content,
        metadata={},
        id_=doc.id,
    )


def _build_chunk_metadata(
    doc: Document,
    node_metadata: Dict[str, Any],
    extra_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Restore document metadata on output chunks after parser execution."""
    return {
        **doc.metadata,
        **node_metadata,
        **extra_metadata,
    }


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
            llama_doc = _to_llama_document(doc)
            
            # Use LlamaIndex built-in splitter
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = _make_chunk(
                    doc,
                    node,
                    idx,
                    {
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
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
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
            llama_doc = _to_llama_document(doc)
            
            # Use LlamaIndex semantic splitter
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = _make_chunk(
                    doc,
                    node,
                    idx,
                    {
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
        # Avoid 128-char leaf level — it explodes chunk count on long PDFs.
        self.chunk_sizes = config.get("chunk_sizes", [2048, 512, 512])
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
            llama_doc = _to_llama_document(doc)
            
            # Use LlamaIndex hierarchical parser
            all_nodes = self.parser.get_nodes_from_documents([llama_doc])
            
            # Get leaf nodes (these will be indexed)
            leaf_nodes = get_leaf_nodes(all_nodes)
            leaf_ids = {node.node_id for node in leaf_nodes}

            # Convert all nodes to Chunks (including parents for context)
            for idx, node in enumerate(all_nodes):
                is_leaf = node.node_id in leaf_ids
                parent_rel = node.relationships.get(NodeRelationship.PARENT)
                parent_id = parent_rel.node_id if parent_rel else None

                chunk = _make_chunk(
                    doc,
                    node,
                    idx,
                    {
                        "chunk_type": "hierarchical_leaf" if is_leaf else "hierarchical_parent",
                        "chunk_strategy": "hierarchical",
                        "should_index": is_leaf,
                        "has_parent": NodeRelationship.PARENT in node.relationships,
                        "has_children": NodeRelationship.CHILD in node.relationships,
                        "parent_id": parent_id,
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
            llama_doc = _to_llama_document(doc)
            
            # Use LlamaIndex splitter with paragraph awareness
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Convert TextNodes to Chunks
            for idx, node in enumerate(nodes):
                chunk = _make_chunk(
                    doc,
                    node,
                    idx,
                    {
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
            llama_doc = _to_llama_document(doc)
            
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
                
                chunk = _make_chunk(
                    doc,
                    node,
                    idx,
                    {
                        "chunk_type": "structure_aware",
                        "chunk_strategy": "structure_aware",
                        "is_structured": True,
                        "likely_table": has_numbers and has_structure,
                    },
                )
                chunks.append(chunk)
        
        logger.info("structure_aware_chunking_completed", num_chunks=len(chunks))
        return chunks


class HtmlAwareChunking(ChunkingStrategy):
    """
    HTML-oriented chunking: split on markdown heading sections and prepend
    page/section context so retrieved chunks stay self-contained.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="html_aware", config=config)
        self.chunk_size = int(config.get("chunk_size", 1024))
        self.overlap = int(config.get("overlap", 50))
        self.splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            paragraph_separator="\n\n",
            secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
        )
        logger.info(
            "html_aware_chunking_initialized",
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

    @staticmethod
    def _section_prefix(doc: Document, heading_path: str) -> str:
        page_title = str(doc.metadata.get("page_title") or "").strip()
        if page_title and heading_path:
            return f"[{page_title} | {heading_path}]"
        if heading_path:
            return f"[{heading_path}]"
        if page_title:
            return f"[{page_title}]"
        return ""

    @staticmethod
    def _chunk_link_metadata(doc: Document, chunk_text: str) -> Dict[str, Any]:
        links = extract_links_from_markdown(chunk_text)
        canonical_url = doc.metadata.get("canonical_url") or doc.metadata.get("page_url")
        source_url = primary_source_url(
            canonical_url=str(canonical_url) if canonical_url else None,
            links=links,
        )
        metadata: Dict[str, Any] = {}
        if links:
            metadata["links"] = links
        if source_url:
            metadata["source_url"] = source_url
        if canonical_url:
            metadata["page_url"] = canonical_url
        return metadata

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for doc in input_data:
            sections = split_markdown_sections(doc.content)
            if not sections:
                llama_doc = _to_llama_document(doc)
                nodes = self.splitter.get_nodes_from_documents([llama_doc])
                for idx, node in enumerate(nodes):
                    link_meta = self._chunk_link_metadata(doc, node.text or "")
                    chunks.append(
                        _make_chunk(
                            doc,
                            node,
                            idx,
                            {
                                "chunk_type": "html_aware",
                                "chunk_strategy": "html_aware",
                                "chunk_size": self.chunk_size,
                                **link_meta,
                            },
                        )
                    )
                continue

            chunk_index = 0
            for heading_path, body in sections:
                prefix = self._section_prefix(doc, heading_path)
                section_text = f"{prefix}\n\n{body}".strip() if prefix else body.strip()
                if not section_text:
                    continue

                llama_doc = _to_llama_document(
                    Document(id=doc.id, content=section_text, metadata={}, source=doc.source)
                )
                nodes = self.splitter.get_nodes_from_documents([llama_doc])
                if not nodes:
                    continue

                for node in nodes:
                    link_meta = self._chunk_link_metadata(doc, node.text or "")
                    chunks.append(
                        _make_chunk(
                            doc,
                            node,
                            chunk_index,
                            {
                                "chunk_type": "html_aware",
                                "chunk_strategy": "html_aware",
                                "chunk_size": self.chunk_size,
                                "heading_path": heading_path or None,
                                "page_title": doc.metadata.get("page_title"),
                                **link_meta,
                            },
                        )
                    )
                    chunk_index += 1

        logger.info("html_aware_chunking_completed", num_chunks=len(chunks))
        return chunks
