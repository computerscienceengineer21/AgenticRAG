"""Parsing strategy implementations."""

from abc import abstractmethod
from typing import Any, Dict, List

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import Document


class ParserStrategy(Strategy[Any, List[Document]]):
    """
    Abstract base class for parsing strategies.
    
    Parsers extract text and metadata from various document formats.
    """

    @abstractmethod
    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        """
        Parse documents.
        
        Args:
            input_data: Input documents
            context: Execution context
            
        Returns:
            List of parsed documents
        """
        raise NotImplementedError


class PyPDFParser(ParserStrategy):
    """
    PDF parser using PyPDF library.

    Suitable for:
    - Text-based PDFs
    - Simple layouts
    - Fast parsing

    input_data: a file path (str) or a list of file paths.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize PyPDF parser."""
        super().__init__(name="pypdf", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        """Parse PDF file(s) and return one Document per file."""
        try:
            import pypdf  # type: ignore
        except ImportError as exc:
            raise ImportError("pypdf is required: pip install pypdf") from exc

        # Accept a single path or a list of paths
        paths: List[str] = [input_data] if isinstance(input_data, str) else list(input_data)

        documents: List[Document] = []
        for path in paths:
            reader = pypdf.PdfReader(path)
            pages_text: List[str] = []
            for page in reader.pages:
                text = page.extract_text() or ""
                pages_text.append(text)

            full_text = "\n".join(pages_text).strip()
            meta = reader.metadata or {}

            documents.append(
                Document(
                    id=path,
                    content=full_text,
                    source=path,
                    metadata={
                        "num_pages": len(reader.pages),
                        "title": meta.get("/Title", ""),
                        "author": meta.get("/Author", ""),
                    },
                )
            )

        return documents


class UnstructuredParser(ParserStrategy):
    """
    Parser using Unstructured library.
    
    Suitable for:
    - Multiple document formats
    - Complex layouts
    - Table extraction
    - Image extraction
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize Unstructured parser."""
        super().__init__(name="unstructured", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        """Parse documents using Unstructured."""
        # TODO: Implement Unstructured parsing
        # - Auto-detect document type
        # - Extract structured elements
        # - Preserve layout information
        
        raise NotImplementedError("Unstructured parsing not yet implemented")


class OCRParser(ParserStrategy):
    """
    OCR-based parser using Tesseract.
    
    Suitable for:
    - Scanned documents
    - Image-based PDFs
    - Handwritten text
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize OCR parser."""
        super().__init__(name="ocr", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        """Parse documents using OCR."""
        # TODO: Implement OCR parsing
        # - Preprocess images
        # - Run OCR
        # - Post-process text
        # - Handle multiple languages
        
        raise NotImplementedError("OCR parsing not yet implemented")


class TikaParser(ParserStrategy):
    """
    Parser using Apache Tika.
    
    Suitable for:
    - Wide format support
    - Metadata extraction
    - Enterprise documents
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize Tika parser."""
        super().__init__(name="tika", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        """Parse documents using Tika."""
        # TODO: Implement Tika parsing
        # - Connect to Tika server
        # - Parse documents
        # - Extract metadata
        
        raise NotImplementedError("Tika parsing not yet implemented")
