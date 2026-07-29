"""Planner-only ingestion analysis tools.

These tools are used by PlannerAgent to derive signals for strategy selection.
Executors must not import or use these.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional

from packages.ingestion.decisioning import DocumentFeatures, detect_document_features


class DetectDocumentFeaturesTool:
    name = "detect_document_features"

    def run(self, *, path: str, max_chars: int = 8000) -> Dict[str, Any]:
        features: DocumentFeatures = detect_document_features(path, max_chars=max_chars)
        return asdict(features)


class InferPdfTextualityTool:
    """Heuristic PDF textual vs scanned signal using pypdf extractable text."""

    name = "infer_pdf_textuality"

    def run(self, *, path: str, max_pages: int = 5) -> Dict[str, Any]:
        try:
            from pypdf import PdfReader
        except Exception:
            return {"is_textual": False, "avg_chars_per_page": 0.0, "reason": "pypdf_unavailable"}

        try:
            reader = PdfReader(path)
            n = min(len(reader.pages), max_pages)
            if n == 0:
                return {"is_textual": False, "avg_chars_per_page": 0.0, "reason": "no_pages"}
            total = 0
            for i in range(n):
                total += len((reader.pages[i].extract_text() or "").strip())
            avg = total / max(n, 1)
            return {
                "is_textual": bool(avg >= 40),
                "avg_chars_per_page": float(avg),
                "reason": "heuristic_avg_chars_per_page",
            }
        except Exception as e:
            return {"is_textual": False, "avg_chars_per_page": 0.0, "reason": f"error:{e}"}


class SummarizeRoutingSignalsTool:
    """Compress raw feature dict into a small set of routing signals."""

    name = "summarize_routing_signals"

    def run(self, *, features: Dict[str, Any], pdf_textuality: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        pdf_textuality = pdf_textuality or {}
        broken_fonts = list((features.get("metadata") or {}).get("broken_fonts") or [])
        return {
            "extension": features.get("extension"),
            "mime_type": features.get("mime_type"),
            "file_size_bytes": features.get("file_size_bytes"),
            "heading_density": features.get("heading_density"),
            "table_density": features.get("table_density"),
            "image_ratio_hint": features.get("image_ratio_hint"),
            "code_block_density": features.get("code_block_density"),
            "citation_density": features.get("citation_density"),
            "ocr_confidence_hint": features.get("ocr_confidence_hint"),
            "pdf_is_textual": pdf_textuality.get("is_textual"),
            "pdf_avg_chars_per_page": pdf_textuality.get("avg_chars_per_page"),
            "has_broken_fonts": bool(broken_fonts),
            "broken_fonts": broken_fonts,
        }
