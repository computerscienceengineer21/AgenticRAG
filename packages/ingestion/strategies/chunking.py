"""Chunking strategy implementations using LlamaIndex."""

from abc import abstractmethod
from typing import Any, Dict, List, Optional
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
from packages.ingestion.utils.segments import (
    KIND_CODE,
    KIND_TABLE,
    Segment,
    TableSegment,
    segment_inventory,
    split_segments,
    split_table_segments,
)
from packages.ingestion.utils.table_format import split_markdown_table
from packages.shared.types import Chunk, Document

logger = structlog.get_logger(__name__)


def _default_table_max_chars() -> int:
    """Chunk budget for tables, from settings.

    Separate from the prose budget because the planner pins that at 512 chars,
    which splits all but the smallest grids.
    """
    try:
        from packages.shared.config import get_settings

        return int(get_settings().table.chunk_max_chars)
    except Exception:  # settings must never break chunking
        return 4000


def _shift_node_offsets(node: TextNode, offset: int) -> None:
    """Re-base a node's char offsets onto the original document.

    Splitters only see the segment handed to them, so their offsets are relative.
    Left unshifted, page and line locators resolve against the wrong position and
    every citation from a table-bearing document points somewhere else.
    """
    if offset <= 0:
        return
    start = getattr(node, "start_char_idx", None)
    end = getattr(node, "end_char_idx", None)
    if start is not None:
        node.start_char_idx = start + offset
    if end is not None:
        node.end_char_idx = end + offset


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


class TableAwareChunking(ChunkingStrategy):
    """Chunking that refuses to cut a table in half.

    Every other strategy here splits on prose boundaries — sentences, paragraphs,
    headings — none of which exist inside a grid. A table split by character count
    loses its header row partway through, and the orphaned fragment is a block of
    numbers with nothing naming the columns. That fragment is still retrievable and
    still cited, which is how a table produces a confidently wrong answer.

    So tables are cut out of the text first and treated as indivisible. Only when a
    table exceeds the budget on its own is it split, and then by row, with the
    caption and header repeated on every part.

    Suitable for:
    - Documents mixing prose and tables (financial reports, policy and fee schedules)
    - Spreadsheets
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize table-aware chunking."""
        super().__init__(name="table_aware", config=config)
        self.chunk_size: int = int(config.get("chunk_size", 512))
        self.overlap: int = int(config.get("overlap", 50))
        # Tables get their own, larger budget: the prose size is tuned for
        # sentences and would split all but the smallest grids.
        self.table_max_chars: int = int(
            config.get("table_max_chars", _default_table_max_chars())
        )
        self.splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            paragraph_separator="\n\n",
            secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
        )
        logger.info(
            "table_aware_chunking_initialized",
            chunk_size=self.chunk_size,
            table_max_chars=self.table_max_chars,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents, keeping every table whole where possible."""
        chunks: List[Chunk] = []
        tables_seen = 0

        for doc in input_data:
            chunk_index = 0
            for segment in split_table_segments(doc.content or ""):
                if segment.is_table:
                    tables_seen += 1
                    for chunk in self._chunk_table(doc, segment, chunk_index):
                        chunks.append(chunk)
                        chunk_index += 1
                else:
                    for chunk in self._chunk_prose(doc, segment, chunk_index):
                        chunks.append(chunk)
                        chunk_index += 1

        logger.info(
            "table_aware_chunking_completed",
            num_chunks=len(chunks),
            tables=tables_seen,
        )
        return chunks

    def _chunk_prose(
        self, doc: Document, segment: "TableSegment", start_index: int
    ) -> List[Chunk]:
        if not segment.text.strip():
            return []
        nodes = self.splitter.get_nodes_from_documents(
            [LlamaDocument(text=segment.text, metadata={}, id_=doc.id)]
        )
        out: List[Chunk] = []
        for offset, node in enumerate(nodes):
            # Re-base offsets onto the original document so page/line locators
            # still resolve — the splitter only saw this segment.
            _shift_node_offsets(node, segment.start)
            out.append(
                _make_chunk(
                    doc,
                    node,
                    start_index + offset,
                    {
                        "chunk_type": "prose",
                        "chunk_strategy": self.name,
                        "content_type": "text",
                    },
                )
            )
        return out

    def _chunk_table(
        self, doc: Document, segment: "TableSegment", start_index: int
    ) -> List[Chunk]:
        return chunk_table_segment(
            doc,
            segment,
            start_index,
            strategy_name=self.name,
            table_max_chars=self.table_max_chars,
        )


def chunk_table_segment(
    doc: Document,
    segment: "Segment",
    start_index: int,
    *,
    strategy_name: str,
    table_max_chars: int,
) -> List[Chunk]:
    """Chunk one table segment: atomic when it fits, row-split with a repeated
    header when it does not, plus a queryable artifact when it is large.

    Shared by every strategy that handles tables so they cannot drift apart.
    """
    parts = split_markdown_table(segment.text, table_max_chars)
    table_id = f"{doc.id}-t{start_index}"
    out: List[Chunk] = []
    queryable_chunks = _maybe_queryable(
        doc, segment, table_id, start_index, strategy_name=strategy_name
    )
    for offset, part in enumerate(parts):
        node = TextNode(text=part.text)
        # A split table's parts no longer map to contiguous source ranges, so
        # anchor every part at the table's start rather than inventing offsets.
        node.start_char_idx = segment.start
        node.end_char_idx = min(segment.end, segment.start + len(part.text))
        metadata: Dict[str, Any] = {
            "chunk_type": "table",
            "chunk_strategy": strategy_name,
            "content_type": "table",
            "segment_kind": KIND_TABLE,
            "table_id": table_id,
            "table_columns": part.columns,
        }
        if part.caption:
            metadata["table_caption"] = part.caption
        if len(parts) > 1:
            metadata["table_part"] = f"{offset + 1}/{len(parts)}"
        out.append(_make_chunk(doc, node, start_index + offset, metadata))
    out.extend(queryable_chunks)
    return out

def _maybe_queryable(
    doc: Document,
    segment: "Segment",
    table_id: str,
    start_index: int,
    *,
    strategy_name: str,
) -> List[Chunk]:
        """Store a large table as a queryable artifact and describe it for retrieval.

        Only worthwhile above a cell threshold: a small table is answerable straight
        from its markdown chunk, and a SQL round-trip would be slower and no more
        accurate. Above it, the rows go to Parquet and what gets embedded is a
        description of the schema — a grid of numbers has almost no lexical signal
        to match a question against, whereas "interest rates by tenure, columns
        tenure/rate" has plenty.

        Returns the schema chunk, or None when the table is small or storage failed.
        """
        try:
            from packages.shared.config import get_settings

            table_settings = get_settings().table
            if not table_settings.query_enabled:
                return []
            min_cells = int(table_settings.query_min_cells)
        except Exception:
            return []

        try:
            from packages.ingestion.utils.segments import surrounding_text
            from packages.table_query.artifacts import (
                caption_from_preamble,
                notes_near_table,
                parse_markdown_grid,
                schema_description,
                write_artifact,
            )
            from packages.table_query.catalog import SCHEMA_CONTENT_TYPE

            caption, header, rows = parse_markdown_grid(segment.text)
            if not header or not rows:
                return []
            if len(header) * (len(rows) + 1) < min_cells:
                return []

            # The segment is only the grid, so the sentence introducing the table
            # and the legend decoding its cells both sit outside it. Recovering them
            # is what makes a table of bare codes findable and interpretable.
            # Wide windows on purpose. A two-column PDF reflows to one stream, so a
            # legend printed under a table can land thousands of characters before
            # its own grid; a few hundred either way finds nothing.
            preamble, epilogue = surrounding_text(
                doc.content or "", segment, before=3500, after=3500
            )
            # The caption is still taken from the line immediately above, where it
            # is reliable — only the legend needs the wider, fuzzier search.
            caption = caption or caption_from_preamble(preamble[-400:])
            notes = notes_near_table(preamble, epilogue)

            page = None
            node = TextNode(text=segment.text)
            node.start_char_idx = segment.start
            node.end_char_idx = segment.end
            probe = _make_chunk(doc, node, start_index, {})
            page = probe.metadata.get("page_start")

            artifact = write_artifact(
                document_id=doc.id,
                table_id=table_id,
                header=header,
                rows=rows,
                caption=caption,
                page=page,
                notes=notes,
            )
            if artifact is None:
                return []

            schema_node = TextNode(text=schema_description(artifact))
            schema_node.start_char_idx = segment.start
            schema_node.end_char_idx = segment.end
            out = [
                _make_chunk(
                    doc,
                    schema_node,
                    start_index,
                    {
                        "chunk_type": "table_schema",
                        "chunk_strategy": strategy_name,
                        "content_type": SCHEMA_CONTENT_TYPE,
                        "table_id": table_id,
                        "table_columns": artifact.columns,
                        "table_artifact_path": artifact.path,
                        **({"table_caption": caption} if caption else {}),
                        **({"table_notes": notes} if notes else {}),
                    },
                )
            ]
            out.extend(
                _row_chunks(
                    doc,
                    segment,
                    artifact,
                    header,
                    rows,
                    start_index,
                    strategy_name=strategy_name,
                    settings=table_settings,
                )
            )
            return out
        except Exception as exc:
            logger.warning(
                "table_artifact_step_failed", table_id=table_id, error=str(exc)
            )
            return []


def _row_chunks(
    doc: Document,
    segment: "Segment",
    artifact: Any,
    header: List[str],
    rows: List[List[str]],
    start_index: int,
    *,
    strategy_name: str,
    settings: Any,
) -> List[Chunk]:
    """Emit one retrievable chunk per row, so a direct lookup needs no SQL.

    The schema chunk makes a table findable; it cannot answer "what does branch
    BR0042 charge?" without generating a query. A row chunk answers that by
    retrieval. Bounded by ``row_index_max_rows`` because one vector per row does not
    scale — beyond the cap the table stays answerable through SQL alone.
    """
    if not getattr(settings, "row_index_enabled", True):
        return []

    from packages.table_query.artifacts import render_rows

    max_rows = int(getattr(settings, "row_index_max_rows", 2000))
    rendered = render_rows(artifact, header, rows, max_rows=max_rows)
    if len(rows) > max_rows:
        logger.info(
            "table_row_index_truncated",
            table_id=artifact.table_id,
            rows=len(rows),
            indexed=len(rendered),
        )

    out: List[Chunk] = []
    for offset, row in enumerate(rendered, start=1):
        node = TextNode(text=row["content"])
        # Rows are not contiguous spans of the source, so anchor them at the table.
        node.start_char_idx = segment.start
        node.end_char_idx = segment.end
        metadata: Dict[str, Any] = {
            "chunk_type": "table_row",
            "chunk_strategy": strategy_name,
            "content_type": "table_row",
            "table_id": artifact.table_id,
            "table_artifact_path": artifact.path,
            "row_id": row["row_id"],
            "table_row_index": row["row_index"],
        }
        if row["primary_key"]:
            metadata["primary_key"] = row["primary_key"]
        if artifact.caption:
            metadata["table_caption"] = artifact.caption
        out.append(_make_chunk(doc, node, start_index + offset, metadata))
    return out


class CompositeChunking(ChunkingStrategy):
    """Route each region of a document to the handler that suits it.

    Every other strategy here applies one policy to a whole file, which is a
    compromise whenever the file is not homogeneous: a bank report is fifty tables
    interleaved with forty pages of prose, and sentence splitting shreds the tables
    while table-safe splitting flattens the prose. The routing decision belongs at the
    segment level, not the document level.

    Segments are detected most-confident-first (parser-emitted table markers, then
    fenced code, then headings, then prose) and each kind gets its own handler:

    - table   — atomic; row-split with the header repeated when oversized
    - code    — atomic; split on blank lines only when it exceeds the budget
    - section — heading kept with its body, split within by sentence
    - prose   — sentence, or semantic when the text is dense and unstructured

    Suitable for:
    - Mixed documents (reports, manuals, runbooks) — the common case
    - Any document, since a homogeneous one degrades to a single prose handler
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize composite chunking."""
        super().__init__(name="composite", config=config)
        self.chunk_size: int = int(config.get("chunk_size", 512))
        self.overlap: int = int(config.get("overlap", 50))
        self.table_max_chars: int = int(
            config.get("table_max_chars", _default_table_max_chars())
        )
        self.code_max_chars: int = int(config.get("code_max_chars", self.table_max_chars))
        # "sentence" | "semantic". Chosen by the planner from measured signals; the
        # strategy honours it but never fails because of it (see _prose_nodes).
        self.prose_handler: str = str(config.get("prose_handler", "sentence")).lower()

        self.splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            paragraph_separator="\n\n",
            secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
        )
        self._semantic_splitter = None

        logger.info(
            "composite_chunking_initialized",
            chunk_size=self.chunk_size,
            table_max_chars=self.table_max_chars,
            prose_handler=self.prose_handler,
        )

    async def execute(
        self,
        input_data: List[Document],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """Chunk documents by routing each segment to its handler."""
        chunks: List[Chunk] = []

        for doc in input_data:
            segments = split_segments(doc.content or "")
            inventory = segment_inventory(segments)
            logger.info(
                "composite_chunking_segmented",
                document_id=doc.id,
                counts=inventory["counts"],
                shares=inventory["shares"],
            )

            index = 0
            for segment in segments:
                produced = self._chunk_segment(doc, segment, index)
                chunks.extend(produced)
                index += len(produced)

        logger.info("composite_chunking_completed", num_chunks=len(chunks))
        return chunks

    def _chunk_segment(
        self, doc: Document, segment: Segment, start_index: int
    ) -> List[Chunk]:
        if segment.kind == KIND_TABLE:
            return self._chunk_table(doc, segment, start_index)
        if segment.kind == KIND_CODE:
            return self._chunk_atomic(doc, segment, start_index, content_type="code")
        return self._chunk_text(doc, segment, start_index)

    def _chunk_atomic(
        self,
        doc: Document,
        segment: Segment,
        start_index: int,
        *,
        content_type: str,
    ) -> List[Chunk]:
        """Keep a segment whole, splitting on blank lines only if it is oversized.

        A code block split mid-statement is unreadable and unrunnable, so the split
        point is always a blank line — never a sentence or character boundary.
        """
        text = segment.text
        if len(text) <= self.code_max_chars:
            parts = [text]
        else:
            parts = []
            current: List[str] = []
            size = 0
            for block in text.split("\n\n"):
                if current and size + len(block) > self.code_max_chars:
                    parts.append("\n\n".join(current))
                    current, size = [], 0
                current.append(block)
                size += len(block) + 2
            if current:
                parts.append("\n\n".join(current))

        out: List[Chunk] = []
        for offset, part in enumerate(parts):
            node = TextNode(text=part)
            node.start_char_idx = segment.start
            node.end_char_idx = min(segment.end, segment.start + len(part))
            metadata: Dict[str, Any] = {
                "chunk_type": content_type,
                "chunk_strategy": self.name,
                "content_type": content_type,
                "segment_kind": segment.kind,
            }
            if len(parts) > 1:
                metadata["segment_part"] = f"{offset + 1}/{len(parts)}"
            out.append(_make_chunk(doc, node, start_index + offset, metadata))
        return out

    def _prose_nodes(self, text: str, doc_id: str) -> List[TextNode]:
        """Split prose, preferring the configured handler but never failing on it.

        Semantic splitting embeds the text at ingest, so it depends on the embedding
        service being up. That is not a good enough reason to fail an ingestion, so a
        failure degrades to sentence splitting.
        """
        llama_doc = LlamaDocument(text=text, metadata={}, id_=doc_id)
        if self.prose_handler == "semantic":
            try:
                if self._semantic_splitter is None:
                    self._semantic_splitter = SemanticSplitterNodeParser(
                        buffer_size=1,
                        embed_model=OllamaEmbedding(
                            model_name=os.getenv(
                                "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest"
                            ),
                            base_url=os.getenv(
                                "OLLAMA_BASE_URL", "http://localhost:11434"
                            ),
                        ),
                        breakpoint_percentile_threshold=95,
                    )
                return self._semantic_splitter.get_nodes_from_documents([llama_doc])
            except Exception as exc:
                logger.warning(
                    "semantic_prose_handler_unavailable_using_sentences", error=str(exc)
                )
        return self.splitter.get_nodes_from_documents([llama_doc])

    def _chunk_text(
        self, doc: Document, segment: Segment, start_index: int
    ) -> List[Chunk]:
        """Chunk prose or a headed section."""
        if not segment.text.strip():
            return []

        nodes = self._prose_nodes(segment.text, doc.id)
        out: List[Chunk] = []
        for offset, node in enumerate(nodes):
            # Handlers only see their segment, so offsets are relative until shifted.
            _shift_node_offsets(node, segment.start)
            out.append(
                _make_chunk(
                    doc,
                    node,
                    start_index + offset,
                    {
                        "chunk_type": segment.kind,
                        "chunk_strategy": self.name,
                        "content_type": "text",
                        "segment_kind": segment.kind,
                    },
                )
            )
        return out

    def _chunk_table(
        self, doc: Document, segment: Segment, start_index: int
    ) -> List[Chunk]:
        """Reuse the shared table path, which already keeps grids intact."""
        return chunk_table_segment(
            doc,
            segment,
            start_index,
            strategy_name=self.name,
            table_max_chars=self.table_max_chars,
        )
