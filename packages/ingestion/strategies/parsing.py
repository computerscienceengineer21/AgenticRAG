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

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import Document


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
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return Document(
        id=str(uuid.uuid4()),
        content=text,
        metadata=meta,
        source=source,
    )


def _partition_unstructured(path: str, strategy: str = "auto", **extra: Any) -> str:
    from unstructured.partition.auto import partition

    elements = partition(filename=path, strategy=strategy, **extra)
    return "\n\n".join(str(el) for el in elements if str(el).strip())


def _unstructured_pdf_extras_missing(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "partition_pdf" in msg or "unstructured[pdf]" in msg


def _fallback_pdf_text(path: str) -> str:
    md = _marker_pdf_to_text(path)
    if md:
        return md
    return _pypdf_fast_text(path)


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
        return text, {
            "library": "pypdf",
            "partition": strategy,
            "fallback": "unstructured_pdf_extras_missing",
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


def _pypdf_fast_text(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n\n".join((p.extract_text() or "") for p in reader.pages)


def _pdfplumber_tables_and_text(path: str) -> Tuple[str, str]:
    """Return (full page text joined, tables section as CSV-like blocks)."""
    try:
        import pdfplumber
    except ImportError:
        return "", ""

    texts: List[str] = []
    table_blocks: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
            for table in page.extract_tables() or []:
                rows = ["\t".join(str(c if c is not None else "") for c in row) for row in table]
                table_blocks.append("\n".join(rows))
    return "\n\n".join(texts), "\n\n--- TABLE ---\n\n".join(table_blocks) if table_blocks else ""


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
            body, tables = _pdfplumber_tables_and_text(path)
            if not body.strip() and not tables.strip():
                text, meta = _partition_with_pdf_fallback(
                    path, "hi_res", pdf_infer_table_structure=True
                )
                meta = {**meta, "fallback": "pdfplumber_missing_or_empty"}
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
                    extra_metadata={"library": "pdfplumber"},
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
            if ext in (".md", ".markdown"):
                text = Path(path).read_text(encoding=str(self.config.get("encoding", "utf-8")), errors="replace")
                lib = "stdlib_markdown"
            elif ext in (".html", ".htm", ".xhtml"):
                text = Path(path).read_text(encoding=str(self.config.get("encoding", "utf-8")), errors="replace")
                lib = "stdlib_html"
            elif ext == ".pdf":
                md = _marker_pdf_to_text(path)
                if md:
                    text = md
                    lib = "marker_pdf"
                else:
                    text = _pypdf_fast_text(path)
                    lib = "pypdf_marker_fallback"
            elif ext in (".doc", ".docx"):
                text, doc_meta = _partition_with_pdf_fallback(path, "fast")
                lib = str(doc_meta.get("library", "unstructured"))
            else:
                text = Path(path).read_text(encoding=str(self.config.get("encoding", "utf-8")), errors="replace")
                lib = "stdlib_text"
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    output_format="markdown" if ext in (".md", ".markdown") else "text",
                    extra_metadata={"library": lib},
                    chunking_hint="general",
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
                text = "\n\n".join(parts)
                meta = {"library": "pytesseract+pymupdf", "page_count": len(parts)}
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
            _, tables = _pdfplumber_tables_and_text(path)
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


class TextParser(ParserStrategy):
    """Plain text files."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="text_parser", config=config)

    async def execute(self, input_data: Any, context: ExecutionContext) -> List[Document]:
        path = _as_path(input_data)

        def _load() -> List[Document]:
            enc = self.config.get("encoding", "utf-8")
            text = Path(path).read_text(encoding=str(enc), errors="replace")
            return [
                _to_document(
                    source=path,
                    text=text,
                    parser_strategy=self.name,
                    extra_metadata={"library": "stdlib"},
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
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = json.dumps(json.load(f), indent=2, ensure_ascii=False)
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
            csv = df.to_csv(index=False)
            return [
                _to_document(
                    source=path,
                    text=csv,
                    parser_strategy=self.name,
                    output_format="dataframe",
                    chunking_hint="tables",
                    extra_metadata={"library": "pandas"},
                )
            ]

        return await asyncio.to_thread(_load)
