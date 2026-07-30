"""Parsing strategies for the Mermaid decision tree (no LangChain).

Libraries used (from the tree only, with optional imports where noted):

- **Apache Tika** — ``tika`` Python bindings
- **Unstructured** — ``fast`` / ``auto`` / ``hi_res`` partition strategies
- **pdfplumber** — PDF tables and text (optional package; falls back to unstructured)
- **Marker / txt** — UTF-8 read for ``.md``; optional ``marker-pdf`` for PDF; else ``pypdf`` speed path
- **pytesseract** (+ **pymupdf** rasterization for PDF pages only as an OCR transport)
- **Sarvam Vision** — HTTP OCR when ``sarvam_api_key`` / ``SARVAM_API_KEY`` is set; else unstructured hi_res

Composite paths merge multiple extractors into one ``Document`` (different parts / libraries).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import structlog

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.ingestion.utils.glyph_repair import (
    repair_pdf_page_texts,
    repair_pdf_pages,
)
from packages.ingestion.utils.locators import build_page_boundaries
from packages.ingestion.utils.table_extract import extract_pdf_tables
from packages.ingestion.utils.table_format import (
    html_table_to_markdown,
    table_to_markdown,
    wrap_table_block,
)
from packages.ingestion.utils.html_extraction import extract_html_to_markdown
from packages.ingestion.utils.text_preservation import (
    detect_encoding_and_read,
    preserve_parsed_text,
)
from packages.shared.types import Document

logger = structlog.get_logger(__name__)


def _as_path(input_data: Any) -> str:
    if isinstance(input_data, str) and input_data.strip():
        return os.path.abspath(input_data)
    if isinstance(input_data, dict):
        p = input_data.get("path")
        if isinstance(p, str) and p.strip():
            return os.path.abspath(p)
    raise ValueError("Parsing input must be a non-empty file path string or dict with 'path'")


def _to_document(
    *,
    source: str,
    text: str,
    parser_strategy: str,
    output_format: str = "text",
    extra_metadata: Optional[Dict[str, Any]] = None,
    chunking_hint: str = "general",
) -> Document:
    meta: Dict[str, Any] = {
        "parser_strategy": parser_strategy,
        "output_format": output_format,
        "chunking_hint": chunking_hint,
        "unicode_normalized": "nfc",
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return Document(
        id=str(uuid.uuid4()),
        content=preserve_parsed_text(text),
        metadata=meta,
        source=source,
    )


def _render_elements(elements: Any) -> Tuple[str, int]:
    """Serialise unstructured elements, keeping table structure where offered.

    ``str(element)`` on a Table collapses the grid into a run of cell text, which
    detaches every value from its column heading. ``unstructured`` already carries
    the structure on ``metadata.text_as_html``, so use it when present.

    Returns ``(text, table_count)``.
    """
    parts: List[str] = []
    table_count = 0
    for el in elements:
        html = getattr(getattr(el, "metadata", None), "text_as_html", None)
        if html:
            markdown = html_table_to_markdown(html)
            if markdown:
                parts.append(wrap_table_block(markdown))
                table_count += 1
                continue
        text = str(el)
        if text.strip():
            parts.append(text)
    return "\n\n".join(parts), table_count


def _partition_unstructured(path: str, strategy: str = "auto", **extra: Any) -> str:
    from unstructured.partition.auto import partition

    elements = partition(filename=path, strategy=strategy, **extra)
    text, _table_count = _render_elements(elements)
    return text


def _partition_docx(path: str, **extra: Any) -> Tuple[str, Dict[str, Any]]:
    """Partition Word documents into flat text for character-offset citations."""
    from unstructured.partition.docx import partition_docx

    elements = partition_docx(filename=path, **extra)
    text, table_count = _render_elements(elements)
    meta: Dict[str, Any] = {"library": "unstructured", "partition": "docx"}
    if table_count:
        meta["table_count"] = table_count
        meta["table_detector"] = "unstructured_text_as_html"
    return text, meta


def _unstructured_pdf_extras_missing(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "partition_pdf" in msg or "unstructured[pdf]" in msg


def _fallback_pdf_text(path: str) -> str:
    md = _marker_pdf_to_text(path)
    if md:
        return md
    text, _, _ = _pdf_pages_and_boundaries(path)
    return text


def _partition_with_pdf_fallback(
    path: str,
    strategy: str = "auto",
    **extra: Any,
) -> Tuple[str, Dict[str, Any]]:
    """
    Run unstructured partition; for PDFs without ``unstructured[pdf]`` extras, fall back to
    marker / ``pypdf`` so parsing still succeeds on a stock install.
    """
    ext = Path(path).suffix.lower()
    if ext in (".doc", ".docx"):
        return _partition_docx(path, **extra)

    attempts = [strategy]
    if strategy in ("fast", "hi_res"):
        attempts.append("auto")
    last_exc: Optional[BaseException] = None
    for strat in attempts:
        try:
            text = _partition_unstructured(path, strategy=strat, **extra)
            return text, {"library": "unstructured", "partition": strat}
        except (TypeError, ValueError) as e:
            last_exc = e
            if ext == ".pdf" and _unstructured_pdf_extras_missing(e):
                break
        except Exception as e:
            last_exc = e
            if ext == ".pdf" and _unstructured_pdf_extras_missing(e):
                break
            raise
    if ext == ".pdf":
        text = _fallback_pdf_text(path)
        _, page_boundaries, num_pages = _pdf_pages_and_boundaries(path)
        return text, {
            "library": "pypdf",
            "partition": strategy,
            "fallback": "unstructured_pdf_extras_missing",
            "page_boundaries": page_boundaries,
            "num_pages": num_pages,
        }
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"unstructured partition failed for {path}")


def _tika_extract(path: str, server_endpoint: Optional[str] = None) -> str:
    from tika import parser

    if server_endpoint:
        os.environ["TIKA_SERVER_ENDPOINT"] = str(server_endpoint)
    parsed = parser.from_file(path)
    return (parsed.get("content") or "").strip()


def _pypdf_pages_and_boundaries(path: str) -> Tuple[str, List[Dict[str, int]], int]:
    """Extract PDF text with per-page char boundaries using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages_text = [(page.extract_text() or "") for page in reader.pages]
    full_text, page_boundaries = build_page_boundaries(pages_text)
    return full_text.strip(), page_boundaries, len(reader.pages)


def _pymupdf_pages_and_boundaries(path: str) -> Tuple[str, List[Dict[str, int]], int]:
    """Extract PDF text with per-page char boundaries using PyMuPDF (fitz).

    PyMuPDF preserves currency, Greek, and sub/superscript glyphs more reliably
    than pypdf for PDFs that embed custom or subset fonts. Text is also repaired
    for known broken fonts (e.g. legacy rupee fonts that emit "`" for ₹).
    """
    text, page_boundaries, num_pages, _stats = repair_pdf_pages(path)
    return text, page_boundaries, num_pages


def _pdf_pages_and_boundaries(path: str) -> Tuple[str, List[Dict[str, int]], int]:
    """Extract PDF text, preferring PyMuPDF and falling back to pypdf."""
    try:
        text, boundaries, num_pages = _pymupdf_pages_and_boundaries(path)
        if text.strip():
            return text, boundaries, num_pages
    except Exception:
        pass
    return _pypdf_pages_and_boundaries(path)


def _pdf_text_with_tables(
    path: str,
) -> Tuple[List[str], int, Any, int, Optional[str]]:
    """Extract a PDF as prose plus markdown tables, with no content duplicated.

    Tables are detected first so their page regions can be excluded from the prose
    stream. Without that exclusion every table would be indexed twice: once as a
    proper markdown grid and once as the flattened cell soup that made table
    answers wrong to begin with — and retrieval would be free to serve the bad
    copy.

    Structure comes from geometry detection; every character comes from PyMuPDF,
    so cell text keeps the same symbol fidelity as the prose.

    Returns ``(pages_text, num_pages, repair_stats, table_count, detector)``.
    """
    tables: List[Any] = []
    detector: Optional[str] = None
    try:
        tables, table_stats = extract_pdf_tables(path)
        detector = table_stats.detector_used
    except Exception as exc:
        # A detection failure must never cost us the prose.
        logger.warning("table_extraction_failed", path=path, error=str(exc))
        tables = []

    exclude: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for table in tables:
        if table.bbox is not None:
            exclude.setdefault(table.page_number - 1, []).append(table.bbox)

    pages_text, num_pages, repair_stats = repair_pdf_page_texts(
        path, exclude_rects=exclude or None
    )

    pages = list(pages_text)
    emitted = 0
    for table in tables:
        block = wrap_table_block(table_to_markdown(table.rows, caption=table.caption))
        if not block:
            continue
        index = table.page_number - 1
        if 0 <= index < len(pages):
            pages[index] = (
                f"{pages[index]}\n\n{block}" if pages[index].strip() else block
            )
            emitted += 1

    return pages, num_pages, repair_stats, emitted, detector


def _pdfplumber_tables_and_text(path: str) -> Tuple[str, str, List[Dict[str, int]]]:
    """Return (full page text joined, tables section, page_boundaries)."""
    try:
        import pdfplumber
    except ImportError:
        return "", "", []

    texts: List[str] = []
    table_blocks: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
            for table in page.extract_tables() or []:
                rows = ["\t".join(str(c if c is not None else "") for c in row) for row in table]
                table_blocks.append("\n".join(rows))
    body_text, page_boundaries = build_page_boundaries(texts)
    tables = "\n\n--- TABLE ---\n\n".join(table_blocks) if table_blocks else ""
    return body_text, tables, page_boundaries


def _marker_pdf_to_text(path: str) -> Optional[str]:
    try:
        from marker.converters.pdf import PdfConverter  # type: ignore[attr-defined]
        from marker.models import create_model_dict  # type: ignore[attr-defined]

        converter = PdfConverter(artifact_dict=create_model_dict())
        rendered = converter(path)
        if hasattr(rendered, "markdown"):
            return str(rendered.markdown)
        return str(rendered)
    except Exception:
        return None


class ParserStrategy(Strategy[Any, List[Document]]):
    """Base for parsing strategies."""

    pass


class TikaParser(ParserStrategy):
    """Apache Tika."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="tika_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        ep = self.config.get("tika_server_endpoint")

        def _load() -> List[Document]:
            text = _tika_extract(path, server_endpoint=ep)
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata={"library": "tika"},
                )
            ]

        return await asyncio.to_thread(_load)


class UnstructuredFastParser(ParserStrategy):
    """Unstructured partition with ``strategy='fast'``."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="unstructured_fast", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            text, meta = _partition_with_pdf_fallback(
                path, "fast", **self.config.get("partition_kwargs", {})
            )
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata=meta,
                )
            ]

        return await asyncio.to_thread(_load)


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
        super().__init__(name="pypdf_parser", config=config)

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
            pages_text = [(page.extract_text() or "") for page in reader.pages]
            full_text, page_boundaries = build_page_boundaries(pages_text)
            meta = reader.metadata or {}

            documents.append(
                Document(
                    id=path,
                    content=preserve_parsed_text(full_text.strip()),
                    source=path,
                    metadata={
                        "num_pages": len(reader.pages),
                        "page_boundaries": page_boundaries,
                        "title": meta.get("/Title", ""),
                        "author": meta.get("/Author", ""),
                        "unicode_normalized": "nfc",
                    },
                )
            )

        return documents


class PyMuPDFParser(ParserStrategy):
    """PyMuPDF (fitz) PDF parser — faithful Unicode/symbol extraction.

    Preferred for PDFs with currency, Greek, or sub/superscript glyphs that pypdf
    tends to drop. Falls back to pypdf when PyMuPDF is unavailable or yields no text.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="pymupdf", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            table_count = 0
            table_detector: Optional[str] = None
            try:
                (
                    pages_text,
                    num_pages,
                    stats,
                    table_count,
                    table_detector,
                ) = _pdf_text_with_tables(path)
                # Boundaries are computed after the tables are spliced in, so a
                # table chunk cites its own page rather than the end of the document.
                text, page_boundaries = build_page_boundaries(pages_text)
                text = text.strip()
                library = "pymupdf"
            except Exception:
                text, page_boundaries, num_pages = _pypdf_pages_and_boundaries(path)
                stats = None
                library = "pypdf_pymupdf_fallback"
            extra_metadata: Dict[str, Any] = {
                "library": library,
                "page_boundaries": page_boundaries,
                "num_pages": num_pages,
            }
            if stats is not None and stats.applied:
                extra_metadata["glyph_repair_chars"] = stats.chars_remapped
                extra_metadata["glyph_repair_fonts"] = stats.fonts_repaired
            if table_count:
                extra_metadata["table_count"] = table_count
                extra_metadata["table_detector"] = table_detector
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="text_and_tables" if table_count else "text",
                    chunking_hint="tables" if table_count else "general",
                    extra_metadata=extra_metadata,
                )
            ]

        return await asyncio.to_thread(_load)


class UnstructuredParser(ParserStrategy):
    """Unstructured default (``auto``) — general accuracy path."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="unstructured", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            text, meta = _partition_with_pdf_fallback(
                path, "auto", **self.config.get("partition_kwargs", {})
            )
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata=meta,
                )
            ]

        return await asyncio.to_thread(_load)


class UnstructuredHiResParser(ParserStrategy):
    """Unstructured ``hi_res`` — layout / vision-quality extraction."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="unstructured_hi_res", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            text, meta = _partition_with_pdf_fallback(
                path, "hi_res", **self.config.get("partition_kwargs", {})
            )
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata=meta,
                )
            ]

        return await asyncio.to_thread(_load)


class PdfPlumberParser(ParserStrategy):
    """pdfplumber — table-focused PDF; text + extracted tables."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="pdfplumber", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            body, tables, page_boundaries = _pdfplumber_tables_and_text(path)
            if not body.strip() and not tables.strip():
                text, meta = _partition_with_pdf_fallback(
                    path, "hi_res", pdf_infer_table_structure=True
                )
                _, fallback_boundaries, num_pages = _pdf_pages_and_boundaries(path)
                meta = {
                    **meta,
                    "fallback": "pdfplumber_missing_or_empty",
                    "page_boundaries": fallback_boundaries,
                    "num_pages": num_pages,
                }
                return [
                    _to_document(
                        source=path,
                        text=text,
                        parser_strategy=self.name,
                        output_format="text",
                        extra_metadata=meta,
                    )
                ]
            text = body.strip()
            if tables.strip():
                text += "\n\n=== TABLES (pdfplumber) ===\n\n" + tables.strip()
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="text_and_dataframe",
                    chunking_hint="tables",
                    extra_metadata={
                        "library": "pdfplumber",
                        "page_boundaries": page_boundaries,
                        "num_pages": len(page_boundaries),
                    },
                )
            ]

        return await asyncio.to_thread(_load)


class MarkerTxtParser(ParserStrategy):
    """Marker / txt — speed text path for MD (read) and PDF (marker or pypdf)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="marker_txt", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        ext = Path(path).suffix.lower()

        def _load() -> List[Document]:
            lib = "marker_or_txt"
            page_boundaries: List[Dict[str, int]] = []
            num_pages = 0
            encoding_used = None
            extra_from_html: Optional[Dict[str, Any]] = None
            if ext in (".md", ".markdown"):
                text, encoding_used = detect_encoding_and_read(Path(path))
                lib = "stdlib_markdown"
            elif ext in (".html", ".htm", ".xhtml"):
                text, html_meta = extract_html_to_markdown(Path(path))
                lib = "html_extraction"
                encoding_used = html_meta.get("encoding_used")
                extra_from_html = html_meta
            elif ext == ".pdf":
                md = _marker_pdf_to_text(path)
                if md:
                    text = md
                    lib = "marker_pdf"
                else:
                    text, page_boundaries, num_pages = _pdf_pages_and_boundaries(path)
                    lib = "pdf_text_marker_fallback"
            elif ext in (".doc", ".docx"):
                text, doc_meta = _partition_with_pdf_fallback(path, "fast")
                lib = str(doc_meta.get("library", "unstructured"))
            else:
                text, encoding_used = detect_encoding_and_read(Path(path))
                lib = "stdlib_text"
            extra_metadata: Dict[str, Any] = {"library": lib}
            if encoding_used:
                extra_metadata["encoding_used"] = encoding_used
            if extra_from_html:
                extra_metadata.update(extra_from_html)
            if ext == ".pdf" and page_boundaries:
                extra_metadata["page_boundaries"] = page_boundaries
                extra_metadata["num_pages"] = num_pages
            html_output = ext in (".md", ".markdown", ".html", ".htm", ".xhtml")
            html_chunk_hint = "structure_aware" if ext in (".html", ".htm", ".xhtml") else "general"
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="markdown" if html_output else "text",
                    extra_metadata=extra_metadata,
                    chunking_hint=html_chunk_hint,
                )
            ]

        return await asyncio.to_thread(_load)


class PyTesseractParser(ParserStrategy):
    """pytesseract — balanced OCR for scanned PDFs / images."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="pytesseract", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        ext = Path(path).suffix.lower()

        def _load() -> List[Document]:
            import io

            import fitz
            import pytesseract
            from PIL import Image

            lang = str(self.config.get("tesseract_lang", "eng"))
            if ext == ".pdf":
                doc = fitz.open(path)
                zoom = float(self.config.get("ocr_zoom", 2.0))
                mat = fitz.Matrix(zoom, zoom)
                parts: List[str] = []
                for page in doc:
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    parts.append(pytesseract.image_to_string(img, lang=lang) or "")
                doc.close()
                text, page_boundaries = build_page_boundaries(parts)
                meta = {
                    "library": "pytesseract+pymupdf",
                    "page_count": len(parts),
                    "page_boundaries": page_boundaries,
                    "num_pages": len(parts),
                }
            else:
                img = Image.open(path)
                text = pytesseract.image_to_string(img, lang=lang) or ""
                meta = {"library": "pytesseract"}
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata=meta,
                )
            ]

        return await asyncio.to_thread(_load)


class SarvamVisionParser(ParserStrategy):
    """Sarvam Vision OCR — HTTP API when configured; else unstructured hi_res."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="sarvam_vision", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        key = self.config.get("sarvam_api_key") or os.environ.get("SARVAM_API_KEY")
        base = str(self.config.get("sarvam_base_url") or os.environ.get("SARVAM_BASE_URL") or "").rstrip("/")

        if not key or not base:
            hi = UnstructuredHiResParser(dict(self.config))
            return await hi.execute(path, context)

        import httpx

        async def _call() -> List[Document]:
            with open(path, "rb") as f:
                b64 = base64.standard_b64encode(f.read()).decode("ascii")
            ext = Path(path).suffix.lower() or ".pdf"
            mime = "application/pdf" if ext == ".pdf" else "application/octet-stream"
            payload = {
                "model": self.config.get("sarvam_model", "sarvam-ocr"),
                "document": {"content": b64, "mime_type": mime},
            }
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            url = f"{base}/v1/ocr/process"
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            text = data.get("text") or data.get("content") or json.dumps(data)
            return [
                _to_document(
                    source=path,
                    text=str(text),
                    parser_strategy=self.name,
                    extra_metadata={"library": "sarvam_vision", "endpoint": url},
                )
            ]

        try:
            return await _call()
        except Exception:
            hi = UnstructuredHiResParser(dict(self.config))
            return await hi.execute(path, context)


class CompositePdfMixParser(ParserStrategy):
    """
    Mix text + tables: Tika (or unstructured fast) for full-document text plus pdfplumber tables.
    Lets different libraries cover different aspects of the same PDF.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="composite_pdf_mix", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            prefer_tika = self.config.get("composite_body", "tika") == "tika"
            if prefer_tika:
                try:
                    body = _tika_extract(path, self.config.get("tika_server_endpoint"))
                except Exception:
                    body, _ = _partition_with_pdf_fallback(path, "fast")
            else:
                body, _ = _partition_with_pdf_fallback(path, "fast")
            _, tables, _ = _pdfplumber_tables_and_text(path)
            if not tables.strip():
                tables, _ = _partition_with_pdf_fallback(
                    path, "hi_res", pdf_infer_table_structure=True
                )
            text = (
                "=== BODY (tika_or_unstructured) ===\n\n"
                + body.strip()
                + "\n\n=== TABLES (pdfplumber_or_unstructured) ===\n\n"
                + tables.strip()
            )
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="text_and_dataframe",
                    chunking_hint="tables",
                    extra_metadata={"library": "composite_tika_pdfplumber_unstructured"},
                )
            ]

        return await asyncio.to_thread(_load)


class HtmlParser(ParserStrategy):
    """HTML — extract main content, card JSON, and heading-structured markdown."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="html_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            text, meta = extract_html_to_markdown(Path(path))
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="markdown",
                    chunking_hint="html_aware",
                    extra_metadata=meta,
                )
            ]

        return await asyncio.to_thread(_load)


class TextParser(ParserStrategy):
    """Plain text files."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="text_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            text, encoding_used = detect_encoding_and_read(Path(path))
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata={"library": "stdlib", "encoding_used": encoding_used},
                )
            ]

        return await asyncio.to_thread(_load)


class JsonParser(ParserStrategy):
    """JSON / XML as text."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="json_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        ext = Path(path).suffix.lower()

        def _load() -> List[Document]:
            if ext == ".xml":
                tree = ET.parse(path)
                text = ET.tostring(tree.getroot(), encoding="unicode", method="xml")
            else:
                raw_text, _ = detect_encoding_and_read(Path(path))
                text = json.dumps(json.loads(raw_text), indent=2, ensure_ascii=False)
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata={"library": "stdlib"},
                )
            ]

        return await asyncio.to_thread(_load)


class PandasParser(ParserStrategy):
    """CSV / Excel tabular."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="pandas_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)
        ext = Path(path).suffix.lower()

        def _load() -> List[Document]:
            import pandas as pd

            if ext == ".csv":
                df = pd.read_csv(path, **self.config.get("read_csv_kwargs", {}))
            elif ext in (".xls", ".xlsx"):
                try:
                    df = pd.read_excel(path, **self.config.get("read_excel_kwargs", {}))
                except Exception:
                    text = _tika_extract(path, self.config.get("tika_server_endpoint"))
                    return [
                        _to_document(
                            source=path,
                            text=text,
                            parser_strategy=self.name,
                            extra_metadata={"library": "tika", "fallback": "pandas_excel"},
                        )
                    ]
            else:
                df = pd.read_csv(path)
            # Markdown rather than raw CSV: it is what the chunker splits on and
            # what survives verbatim into the LLM context block, so a spreadsheet
            # reads the same as a table lifted out of a PDF.
            rows = [[str(c) for c in df.columns]]
            rows.extend([["" if v is None else str(v) for v in row] for row in df.itertuples(index=False)])
            text = wrap_table_block(
                table_to_markdown(rows, caption=Path(path).stem)
            ) or df.to_csv(index=False)
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="text_and_tables",
                    chunking_hint="tables",
                    extra_metadata={
                        "library": "pandas",
                        "table_count": 1,
                        "table_detector": "pandas",
                        "table_rows": int(df.shape[0]),
                        "table_columns": [str(c) for c in df.columns],
                    },
                )
            ]

        return await asyncio.to_thread(_load)
