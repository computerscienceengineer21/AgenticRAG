"""Document classifier for determining document type."""

import re
from enum import Enum
from typing import Optional
import structlog

logger = structlog.get_logger(__name__)


class DocumentType(str, Enum):
    """Document type enumeration."""
    
    NARRATIVE = "narrative"
    STRUCTURED = "structured"
    SEMI_STRUCTURED = "semi_structured"


class DocumentClassifier:
    """
    Classify documents into narrative, structured, or semi-structured types.
    
    Uses heuristics to analyze document content and structure.
    Can be enhanced with LLM-based classification (e.g., Gemma 3 27B).
    """
    
    def __init__(self, use_llm: bool = False, llm_model: Optional[str] = None):
        """
        Initialize document classifier.
        
        Args:
            use_llm: Whether to use LLM for classification
            llm_model: LLM model name (e.g., "gemma-3-27b")
        """
        self.use_llm = use_llm
        self.llm_model = llm_model
        self.logger = logger
    
    def classify(self, text: str) -> str:
        """
        Classify document type.
        
        Args:
            text: Document text
            
        Returns:
            Document type: "narrative", "structured", or "semi_structured"
        """
        if self.use_llm:
            return self._classify_with_llm(text)
        else:
            return self._classify_with_heuristics(text)
    
    def _classify_with_heuristics(self, text: str) -> str:
        """
        Classify document using heuristic rules.
        
        Args:
            text: Document text
            
        Returns:
            Document type
        """
        if not text or len(text.strip()) < 50:
            return DocumentType.NARRATIVE
        
        # Calculate structural indicators
        metrics = self._calculate_structural_metrics(text)
        
        # Decision logic
        if metrics["table_density"] > 0.3 or metrics["numeric_density"] > 0.4:
            # High table/numeric content = structured
            return DocumentType.STRUCTURED
        
        elif metrics["has_headings"] and metrics["mixed_content"]:
            # Has headings and mixed content = semi-structured
            return DocumentType.SEMI_STRUCTURED
        
        elif metrics["paragraph_density"] > 0.7:
            # Mostly paragraphs = narrative
            return DocumentType.NARRATIVE
        
        else:
            # Default to semi-structured for mixed cases
            return DocumentType.SEMI_STRUCTURED
    
    def _calculate_structural_metrics(self, text: str) -> dict:
        """
        Calculate structural metrics for classification.
        
        Args:
            text: Document text
            
        Returns:
            Dictionary of structural metrics
        """
        text_length = len(text)
        
        # Table indicators
        pipe_count = text.count('|')
        tab_count = text.count('\t')
        table_density = (pipe_count + tab_count) / max(text_length, 1)
        
        # Numeric density
        numbers = re.findall(r'\d+', text)
        numeric_chars = sum(len(n) for n in numbers)
        numeric_density = numeric_chars / max(text_length, 1)
        
        # Heading indicators
        heading_patterns = [
            r'^#{1,6}\s+.+$',  # Markdown headings
            r'^[A-Z][A-Za-z\s]+:$',  # Title case with colon
            r'^\d+\.\s+[A-Z]',  # Numbered sections
        ]
        has_headings = any(
            re.search(pattern, text, re.MULTILINE)
            for pattern in heading_patterns
        )
        
        # Paragraph density
        paragraphs = text.split('\n\n')
        paragraph_count = len([p for p in paragraphs if len(p.strip()) > 50])
        paragraph_density = paragraph_count / max(len(paragraphs), 1)
        
        # Mixed content (both narrative and structured)
        has_tables = table_density > 0.1
        has_paragraphs = paragraph_density > 0.3
        mixed_content = has_tables and has_paragraphs
        
        return {
            "table_density": table_density,
            "numeric_density": numeric_density,
            "has_headings": has_headings,
            "paragraph_density": paragraph_density,
            "mixed_content": mixed_content,
        }
    
    def _classify_with_llm(self, text: str) -> str:
        """
        Classify document using LLM (e.g., Gemma 3 27B).
        
        Args:
            text: Document text
            
        Returns:
            Document type
        """
        # TODO: Implement LLM-based classification
        # This would send a sample of the document to the LLM
        # with a prompt asking it to classify the document type
        
        self.logger.warning(
            "LLM classification not yet implemented, falling back to heuristics"
        )
        return self._classify_with_heuristics(text)
    
    def classify_with_confidence(self, text: str) -> tuple[str, float]:
        """
        Classify document and return confidence score.
        
        Args:
            text: Document text
            
        Returns:
            Tuple of (document_type, confidence_score)
        """
        doc_type = self.classify(text)
        
        # Calculate confidence based on how strongly metrics indicate the type
        metrics = self._calculate_structural_metrics(text)
        
        if doc_type == DocumentType.STRUCTURED:
            confidence = min(1.0, metrics["table_density"] + metrics["numeric_density"])
        elif doc_type == DocumentType.NARRATIVE:
            confidence = metrics["paragraph_density"]
        else:  # semi_structured
            confidence = 0.7 if metrics["mixed_content"] else 0.5
        
        return doc_type, confidence
