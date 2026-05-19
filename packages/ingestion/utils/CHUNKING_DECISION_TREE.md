# Agent-Based Financial Document Chunking Decision Tree

## Overview

This implementation provides an intelligent, agent-based chunking system that automatically selects the optimal chunking strategy based on document characteristics. It uses LlamaIndex's built-in node parsers for robust, production-ready chunking.

## Decision Tree Flow

```
START
  ↓
┌─────────────────────────────────┐
│ ChunkingAgent receives document │
└─────────────────────────────────┘
  ↓
┌─────────────────────────────────┐
│ Classify Document Type          │
│ (DocumentClassifier)            │
└─────────────────────────────────┘
  ↓
  ├─→ NARRATIVE ──────────────────┐
  │                                │
  ├─→ STRUCTURED ─────────────────┤
  │                                │
  └─→ SEMI-STRUCTURED ────────────┤
                                   ↓
```

### 1. Narrative Branch (Green)

```
NARRATIVE Document
  ↓
┌─────────────────────────────────┐
│ Calculate Entropy               │
│ (EntropyCalculator)             │
│ - Shannon entropy               │
│ - Topic shift entropy           │
│ - Structural variance           │
└─────────────────────────────────┘
  ↓
  ├─→ LOW ENTROPY ────────────────┐
  │   (< 0.3)                      │
  │   ↓                            │
  │   Fixed Size Chunking          │
  │   (SentenceSplitter)           │
  │   - Stable, repetitive text    │
  │   - 512 tokens, 50 overlap     │
  │                                │
  ├─→ MEDIUM ENTROPY ─────────────┤
  │   (0.3 - 0.6)                  │
  │   ↓                            │
  │   Late Chunking                │
  │   (SentenceSplitter)           │
  │   - Paragraph-aware            │
  │   - Natural section breaks     │
  │   - 1024 tokens                │
  │                                │
  └─→ HIGH ENTROPY ───────────────┤
      (> 0.6)                      │
      ↓                            │
      Semantic Chunking            │
      (SemanticSplitterNodeParser) │
      - Embedding-based splits     │
      - Topic shift detection      │
      - Adaptive chunk sizes       │
                                   ↓
```

### 2. Structured Branch (Blue)

```
STRUCTURED Document
  ↓
┌─────────────────────────────────┐
│ Detect Tables + Numeric Density │
│ - Pipe characters (|)           │
│ - Tab characters                │
│ - Numeric content > 40%         │
└─────────────────────────────────┘
  ↓
┌─────────────────────────────────┐
│ Structure-Aware Chunking        │
│ (MarkdownNodeParser)            │
│ - Preserves table structure     │
│ - Maintains formatting          │
│ - Keeps rows/columns together   │
└─────────────────────────────────┘
  ↓
```

### 3. Semi-Structured Branch (Orange)

```
SEMI-STRUCTURED Document
  ↓
┌─────────────────────────────────┐
│ Hierarchical Chunking           │
│ (HierarchicalNodeParser)        │
│ - Parent chunks (2048 tokens)   │
│ - Child chunks (512 tokens)     │
│ - Leaf chunks (128 tokens)      │
│ - Maintains relationships       │
└─────────────────────────────────┘
  ↓
```

### 4. Final Merge Layer (Purple)

```
All branches converge
  ↓
┌─────────────────────────────────┐
│ Add Unified Metadata            │
│ - chunk_type                    │
│ - chunk_strategy                │
│ - document_type                 │
│ - processing_branch             │
│ - entropy_level (if narrative)  │
│ - parent/child relationships    │
│ - page/section numbers          │
└─────────────────────────────────┘
  ↓
┌─────────────────────────────────┐
│ Return Chunks                   │
│ Ready for embedding & indexing  │
└─────────────────────────────────┘
  ↓
END
```

## Components

### 1. ChunkingAgent (Orchestrator)

**Location**: `packages/ingestion/chunking_agent.py`

**Responsibilities**:
- Orchestrates the entire decision tree
- Classifies documents
- Routes to appropriate strategies
- Adds unified metadata
- Handles errors and logging

**Key Methods**:
- `_execute_internal()`: Main orchestration logic
- `_process_narrative()`: Handles narrative documents with entropy calculation
- `_process_structured()`: Handles structured documents
- `_process_semi_structured()`: Handles semi-structured documents
- `_execute_strategy()`: Executes a specific chunking strategy

### 2. DocumentClassifier

**Location**: `packages/ingestion/utils/document_classifier.py`

**Responsibilities**:
- Classifies documents into narrative, structured, or semi-structured
- Uses heuristic analysis (can be enhanced with LLM)
- Provides confidence scores

**Classification Logic**:
- **Structured**: High table density (>30%) OR high numeric density (>40%)
- **Semi-Structured**: Has headings AND mixed content (tables + paragraphs)
- **Narrative**: High paragraph density (>70%)

### 3. EntropyCalculator

**Location**: `packages/ingestion/utils/entropy_calculator.py`

**Responsibilities**:
- Calculates multiple entropy metrics
- Classifies entropy level (low/medium/high)
- Provides detailed metrics for analysis

**Entropy Metrics**:
- **Shannon Entropy**: Information density, vocabulary diversity
- **Topic Shift Entropy**: Sentence length variance, topic changes
- **Structural Variance**: Formatting elements, lists, tables
- **Combined Entropy**: Weighted combination (50% Shannon + 30% Topic + 20% Structural)

**Entropy Levels**:
- **Low** (< 0.3): Repetitive, stable content → Fixed chunking
- **Medium** (0.3 - 0.6): Structured narrative → Late chunking
- **High** (> 0.6): Diverse topics → Semantic chunking

### 4. Chunking Strategies

**Location**: `packages/ingestion/strategies/chunking.py`

All strategies use LlamaIndex built-in node parsers:

#### FixedChunking
- **LlamaIndex Component**: `SentenceSplitter`
- **Use Case**: Low entropy narrative documents
- **Parameters**: chunk_size=512, overlap=50
- **Features**: Respects sentence boundaries, fast processing

#### LateChunking
- **LlamaIndex Component**: `SentenceSplitter` with paragraph awareness
- **Use Case**: Medium entropy narrative documents
- **Parameters**: chunk_size=1024, paragraph_separator="\n\n\n"
- **Features**: Natural section breaks, chapter-aware

#### SemanticChunking
- **LlamaIndex Component**: `SemanticSplitterNodeParser`
- **Use Case**: High entropy narrative documents
- **Parameters**: buffer_size=1, breakpoint_percentile=95
- **Features**: Embedding-based splits, topic shift detection, adaptive sizes

#### StructureAwareChunking
- **LlamaIndex Component**: `MarkdownNodeParser`
- **Use Case**: Structured documents (tables, financial statements)
- **Features**: Preserves table structure, maintains formatting

#### HierarchicalChunking
- **LlamaIndex Component**: `HierarchicalNodeParser`
- **Use Case**: Semi-structured documents
- **Parameters**: chunk_sizes=[2048, 512, 128]
- **Features**: Multi-level parent-child relationships, AutoMergingRetriever support

## Usage

### Basic Usage (Automatic Decision Tree)

```python
from packages.ingestion import ChunkingAgent
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.shared.types import Document

# Initialize agent
strategy_registry = StrategyRegistry()
tool_registry = ToolRegistry()
agent = ChunkingAgent(strategy_registry, tool_registry)

# Prepare documents (already parsed by ParsingAgent)
documents = [
    Document(
        id="doc1",
        content="Your document text here...",
        metadata={"source": "financial_report.pdf"}
    )
]

# Chunk documents (automatic strategy selection)
chunks = await agent.chunk(documents)

# Chunks will have metadata indicating:
# - document_type: "narrative", "structured", or "semi_structured"
# - processing_branch: Which branch of decision tree was used
# - chunk_strategy: Which strategy was applied
# - entropy_level: "low", "medium", or "high" (for narrative)
```

### Manual Strategy Override

```python
# Bypass decision tree and use specific strategy
chunks = await agent.chunk(
    documents,
    strategy="semantic",  # Force semantic chunking
    chunk_size=1024
)
```

### Page-by-Page Processing

```python
# For large documents, process page by page
pages = [
    {
        "text": "Page 1 content...",
        "page_number": 1,
        "metadata": {"section": "Introduction"}
    },
    {
        "text": "Page 2 content...",
        "page_number": 2,
        "metadata": {"section": "Methods"}
    }
]

# Convert pages to documents
documents = [
    Document(
        id=f"page_{p['page_number']}",
        content=p["text"],
        metadata=p["metadata"]
    )
    for p in pages
]

chunks = await agent.chunk(documents)
```

## Metadata Structure

Each chunk includes comprehensive metadata:

```python
{
    # Core chunk info
    "chunk_type": "semantic",  # Type of chunk
    "chunk_strategy": "semantic",  # Strategy used
    "chunk_index": 0,  # Index within document
    "document_id": "doc1",  # Parent document ID
    
    # Classification info
    "document_type": "narrative",  # Document classification
    "processing_branch": "narrative",  # Decision tree branch
    "classification_confidence": 0.85,  # Confidence score
    
    # Entropy info (for narrative documents)
    "entropy_level": "high",  # low/medium/high
    "combined_entropy": 0.72,  # Combined entropy score
    "shannon_entropy": 8.5,  # Shannon entropy
    "topic_shift_entropy": 0.65,  # Topic shift score
    "structural_variance": 0.15,  # Structural variance
    
    # Hierarchical info (for hierarchical chunks)
    "should_index": True,  # Whether to index this chunk
    "has_parent": True,  # Has parent chunk
    "has_children": False,  # Has child chunks
    "parent_id": "parent_chunk_id",  # Parent chunk ID
    
    # Structure info (for structured documents)
    "is_structured": True,  # Is structured content
    "likely_table": True,  # Likely contains table
    
    # Original document metadata
    "source": "financial_report.pdf",
    "page_number": 1,
    # ... any other metadata from original document
}
```

## Benefits of This Approach

### 1. Automatic Optimization
- No manual strategy selection needed
- Adapts to document characteristics
- Optimal chunking for each document type

### 2. Production-Ready
- Uses battle-tested LlamaIndex components
- Robust error handling
- Comprehensive logging

### 3. Flexible
- Can override with manual strategy
- Configurable parameters
- Extensible for new strategies

### 4. Intelligent
- Entropy-based decision making
- Document type classification
- Context-aware chunking

### 5. Metadata-Rich
- Detailed chunk metadata
- Traceability
- Debugging support

## Configuration

### Environment Variables

```bash
# OpenAI API key (for semantic chunking embeddings)
OPENAI_API_KEY=your_key_here

# Optional: Use LLM for document classification
USE_LLM_CLASSIFIER=false
LLM_CLASSIFIER_MODEL=gemma-3-27b
```

### Strategy Parameters

```python
# Fixed chunking
{
    "chunk_size": 512,
    "overlap": 50
}

# Late chunking
{
    "chunk_size": 1024,
    "overlap": 50
}

# Semantic chunking
{
    "buffer_size": 1,
    "breakpoint_percentile": 95,
    "embedding_model": "text-embedding-3-small"
}

# Hierarchical chunking
{
    "chunk_sizes": [2048, 512, 128],
    "chunk_overlap": 20
}

# Structure-aware chunking
{
    "chunk_size": 1024,
    "overlap": 50
}
```

## Integration with RAG Pipeline

```python
# Complete ingestion pipeline
from packages.ingestion import ParsingAgent, ChunkingAgent, EmbeddingAgent

# 1. Parse documents
parsing_agent = ParsingAgent(strategy_registry, tool_registry)
documents = await parsing_agent.parse(pdf_files, strategy="pypdf")

# 2. Chunk documents (automatic strategy selection)
chunking_agent = ChunkingAgent(strategy_registry, tool_registry)
chunks = await chunking_agent.chunk(documents)

# 3. Embed chunks
embedding_agent = EmbeddingAgent(strategy_registry, tool_registry)
embedded_chunks = await embedding_agent.embed(chunks)

# 4. Store in vector database
# ... store embedded_chunks in your vector store
```

## Future Enhancements

### 1. LLM-Based Classification
- Use Gemma 3 27B or similar for document classification
- More accurate type detection
- Better handling of edge cases

### 2. Sliding Window Overlap
- For high turbulence text
- Configurable overlap strategies
- Context preservation

### 3. Custom Strategies
- Domain-specific chunking strategies
- Industry-specific optimizations
- Custom entropy calculations

### 4. Adaptive Parameters
- Dynamic chunk size adjustment
- Learning from retrieval performance
- Feedback-based optimization

## Troubleshooting

### Issue: Chunks too large/small

**Solution**: Adjust chunk_size parameter or use manual strategy override

```python
chunks = await agent.chunk(documents, chunk_size=1024)
```

### Issue: Wrong strategy selected

**Solution**: Check document classification and entropy calculation

```python
# Debug classification
doc_type, confidence = agent.classifier.classify_with_confidence(text)
print(f"Type: {doc_type}, Confidence: {confidence}")

# Debug entropy
metrics = agent.entropy_calculator.get_entropy_metrics(text)
print(f"Entropy: {metrics}")
```

### Issue: Missing metadata

**Solution**: Ensure original documents have metadata

```python
document = Document(
    id="doc1",
    content=text,
    metadata={
        "source": "file.pdf",
        "page_number": 1,
        # Add all relevant metadata here
    }
)
```

## References

- [LlamaIndex Node Parsers](https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/)
- [Semantic Chunking](https://docs.llamaindex.ai/en/stable/examples/node_parsers/semantic_chunking/)
- [Hierarchical Node Parser](https://docs.llamaindex.ai/en/stable/examples/retrievers/auto_merging_retriever/)
