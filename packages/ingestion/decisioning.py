"""Dynamic ingestion decisioning primitives (classification, routing, quality)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import mimetypes
import re

import structlog
import yaml

from packages.ingestion.utils.glyph_repair import detect_broken_fonts
from packages.ingestion.utils.text_preservation import garbled_char_ratio

logger = structlog.get_logger(__name__)

DocumentCategory = Literal[
    "narrative_text",
    "academic_paper",
    "legal_contract",
    "financial_report",
    "technical_documentation",
    "markdown_knowledge_base",
    "faq",
    "structured_tables",
    "scanned_document",
    "mixed_multimodal_document",
    "forms",
    "manuals",
]


@dataclass
class DocumentFeatures:
    path: str
    extension: str
    mime_type: str
    file_size_bytes: int
    text_sample: str = ""
    page_count_hint: int = 0
    char_density_hint: float = 0.0
    heading_density: float = 0.0
    table_density: float = 0.0
    image_ratio_hint: float = 0.0
    citation_density: float = 0.0
    code_block_density: float = 0.0
    ocr_confidence_hint: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassificationResult:
    category: DocumentCategory
    confidence: float
    signals: Dict[str, float] = field(default_factory=dict)
    labels: Dict[str, Any] = field(default_factory=dict)


class BaseClassifierPlugin:
    name: str = "base"

    def classify(self, features: DocumentFeatures) -> Optional[ClassificationResult]:
        raise NotImplementedError


class HeuristicClassifierPlugin(BaseClassifierPlugin):
    name = "heuristic"

    def classify(self, features: DocumentFeatures) -> Optional[ClassificationResult]:
        text = features.text_sample
        ext = features.extension
        lowered = text.lower()
        has_abstract = "abstract" in lowered and "references" in lowered
        has_legal = any(k in lowered for k in ("whereas", "hereby", "indemnify", "governing law"))
        has_finance = any(k in lowered for k in ("balance sheet", "cash flow", "ebitda", "income statement"))
        has_manual = any(k in lowered for k in ("step 1", "troubleshooting", "installation", "warning"))
        has_faq = lowered.count("q:") + lowered.count("faq") > 1
        has_code = "```" in text or features.code_block_density > 0.12
        has_markdown = ext in ("md", "markdown")
        high_tables = features.table_density > 0.30
        high_images = features.image_ratio_hint > 0.55
        low_chars = features.char_density_hint < 40
        scanned = low_chars and high_images

        if scanned:
            return ClassificationResult("scanned_document", 0.87, {"scanned_signal": 0.87})
        if has_abstract and features.citation_density > 0.02:
            return ClassificationResult("academic_paper", 0.82, {"citation_density": features.citation_density})
        if has_legal:
            return ClassificationResult("legal_contract", 0.78, {"legal_terms": 0.78})
        if has_finance or high_tables:
            category: DocumentCategory = "financial_report" if has_finance else "structured_tables"
            return ClassificationResult(category, 0.8, {"table_density": features.table_density})
        if has_code:
            return ClassificationResult("technical_documentation", 0.77, {"code_density": features.code_block_density})
        if has_markdown and features.heading_density > 0.01:
            return ClassificationResult("markdown_knowledge_base", 0.74, {"heading_density": features.heading_density})
        if has_faq:
            return ClassificationResult("faq", 0.72, {"faq_signal": 0.72})
        if has_manual:
            return ClassificationResult("manuals", 0.7, {"manual_terms": 0.7})
        if high_images and features.heading_density > 0.01:
            return ClassificationResult("mixed_multimodal_document", 0.66, {"image_ratio": features.image_ratio_hint})
        return ClassificationResult("narrative_text", 0.62, {"default": 0.62})


class DocumentClassifierEngine:
    """Plugin-based classifier stage for ingestion routing."""

    def __init__(self, plugins: Optional[List[BaseClassifierPlugin]] = None) -> None:
        self.plugins = plugins or [HeuristicClassifierPlugin()]

    def classify(self, features: DocumentFeatures) -> ClassificationResult:
        results: List[ClassificationResult] = []
        for plugin in self.plugins:
            result = plugin.classify(features)
            if result is not None:
                results.append(result)
        if not results:
            return ClassificationResult("narrative_text", 0.5, {"fallback": 0.5})
        return max(results, key=lambda r: r.confidence)


@dataclass
class RoutingDecision:
    parser_candidates: List[str]
    chunker_candidates: List[str]
    require_ocr: bool
    table_mode: str
    multimodal_mode: str
    confidence: float
    fallback_chain: List[str] = field(default_factory=list)


class IngestionPolicyRouter:
    """
    Declarative policy router compiled from YAML.

    The file can define per-extension and per-category parser/chunker chains.
    """

    def __init__(self, policy_path: str) -> None:
        self.policy_path = policy_path
        self.policy = self._load_policy(policy_path)

    def _load_policy(self, path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        return loaded

    def route(self, features: DocumentFeatures, classification: ClassificationResult) -> RoutingDecision:
        ext = features.extension
        ext_rules = self.policy.get("extensions", {}).get(ext, {})
        category_rules = self.policy.get("categories", {}).get(classification.category, {})
        defaults = self.policy.get("defaults", {})

        parser_candidates = (
            category_rules.get("parsers")
            or ext_rules.get("parsers")
            or defaults.get("parsers", ["unstructured"])
        )

        # When a PDF embeds a known broken symbol font (e.g. legacy rupee fonts that
        # emit "`" for ₹), force the glyph-repair-capable parser to the front. Only
        # the PyMuPDF parser applies font-scoped glyph repair, so other parsers would
        # otherwise persist the corrupted codepoint into the index.
        if features.metadata.get("broken_fonts"):
            parser_candidates = ["pymupdf"] + [
                p for p in parser_candidates if p != "pymupdf"
            ]
        chunker_candidates = (
            category_rules.get("chunkers")
            or ext_rules.get("chunkers")
            or defaults.get("chunkers", ["fixed"])
        )

        require_ocr = bool(
            category_rules.get("require_ocr")
            if "require_ocr" in category_rules
            else ext_rules.get("require_ocr", False)
        )
        table_mode = str(category_rules.get("table_mode", ext_rules.get("table_mode", "auto")))
        multimodal_mode = str(
            category_rules.get("multimodal_mode", ext_rules.get("multimodal_mode", "text_first"))
        )
        fallback_chain = list(category_rules.get("fallback_chain", defaults.get("fallback_chain", [])))
        confidence = float(classification.confidence)

        return RoutingDecision(
            parser_candidates=list(parser_candidates),
            chunker_candidates=list(chunker_candidates),
            require_ocr=require_ocr,
            table_mode=table_mode,
            multimodal_mode=multimodal_mode,
            confidence=confidence,
            fallback_chain=fallback_chain,
        )


@dataclass
class ParseQualityReport:
    text_coverage: float
    garbled_ratio: float
    heading_quality: float
    table_signal: float
    empty_ratio: float
    score: float
    should_fallback: bool


class ParseQualityEvaluator:
    """Fast heuristic parsing quality evaluator used for parser failover."""

    def __init__(self, min_score: float = 0.5, max_garbled_ratio: float = 0.2) -> None:
        self.min_score = min_score
        self.max_garbled_ratio = max_garbled_ratio

    def evaluate(self, content: str, page_count_hint: int = 1) -> ParseQualityReport:
        text = content or ""
        lines = [ln for ln in text.splitlines() if ln.strip()]
        total_chars = max(len(text), 1)
        coverage = min(1.0, len(text.strip()) / max(200 * max(page_count_hint, 1), 1))

        garbled_ratio = garbled_char_ratio(text)

        heading_hits = len(re.findall(r"(^#{1,6}\s)|(^\d+\.\s+[A-Z])", text, flags=re.MULTILINE))
        heading_quality = min(1.0, heading_hits / max(len(lines), 1) * 8)

        table_hits = text.count("|") + text.count("\t")
        table_signal = min(1.0, table_hits / max(total_chars * 0.04, 1))

        empty_ratio = 1.0 if not text.strip() else 0.0
        score = max(
            0.0,
            min(
                1.0,
                0.45 * coverage + 0.25 * heading_quality + 0.2 * table_signal + 0.1 * (1 - garbled_ratio),
            ),
        )

        should_fallback = bool(score < self.min_score or garbled_ratio > self.max_garbled_ratio or empty_ratio > 0)
        return ParseQualityReport(
            text_coverage=coverage,
            garbled_ratio=garbled_ratio,
            heading_quality=heading_quality,
            table_signal=table_signal,
            empty_ratio=empty_ratio,
            score=score,
            should_fallback=should_fallback,
        )


def _extract_pdf_features(resolved: str, max_chars: int) -> dict[str, Any]:
    """Extract lightweight planner signals from a PDF when pypdf is available."""
    try:
        from pypdf import PdfReader
    except Exception:
        return {
            "text_sample": "",
            "page_count_hint": 0,
            "char_density_hint": 0.0,
            "image_ratio_hint": 0.0,
            "ocr_confidence_hint": 0.0,
            "metadata": {"pdf_feature_status": "pypdf_unavailable"},
        }

    try:
        reader = PdfReader(resolved)
        page_count = len(reader.pages)
        sample_parts: list[str] = []
        total_chars = 0
        pages_with_images = 0

        for page in reader.pages:
            page_text = (page.extract_text() or "").strip()
            total_chars += len(page_text)
            if page_text and len(" ".join(sample_parts)) < max_chars:
                remaining = max_chars - len(" ".join(sample_parts))
                sample_parts.append(page_text[:remaining])

            try:
                images = getattr(page, "images", None)
                if images and len(images) > 0:
                    pages_with_images += 1
            except Exception:
                # Some pypdf versions/backends do not expose image metadata consistently.
                pass

        char_density = float(total_chars / max(page_count, 1)) if page_count else 0.0
        image_ratio = float(pages_with_images / max(page_count, 1)) if page_count else 0.0
        text_sample = "\n".join(part for part in sample_parts if part)[:max_chars]

        if char_density >= 80:
            ocr_confidence = 1.0
        elif char_density >= 40:
            ocr_confidence = 0.7
        elif char_density > 0:
            ocr_confidence = 0.35
        else:
            ocr_confidence = 0.0

        return {
            "text_sample": text_sample,
            "page_count_hint": page_count,
            "char_density_hint": char_density,
            "image_ratio_hint": image_ratio,
            "ocr_confidence_hint": ocr_confidence,
            "metadata": {
                "pdf_feature_status": "ok",
                "pdf_text_extractable": bool(total_chars > 0),
                "pdf_pages_with_images": pages_with_images,
            },
        }
    except Exception as exc:
        return {
            "text_sample": "",
            "page_count_hint": 0,
            "char_density_hint": 0.0,
            "image_ratio_hint": 0.0,
            "ocr_confidence_hint": 0.0,
            "metadata": {
                "pdf_feature_status": "error",
                "pdf_feature_error": str(exc),
            },
        }


def detect_document_features(path: str, max_chars: int = 8000) -> DocumentFeatures:
    """Detect file, mime, and lightweight structural signals for routing."""
    resolved = str(Path(path).resolve())
    ext = Path(resolved).suffix.lower().lstrip(".")
    mime_type, _ = mimetypes.guess_type(resolved)
    mime = mime_type or "application/octet-stream"

    try:
        size = Path(resolved).stat().st_size
    except OSError:
        size = 0

    sample = ""
    page_count_hint = 0
    char_density_hint = 0.0
    image_ratio_hint = 0.0
    ocr_confidence_hint = 0.0
    metadata: Dict[str, Any] = {}
    if ext in ("md", "markdown", "txt", "text", "html", "htm"):
        try:
            with open(resolved, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(max_chars)
        except Exception:
            sample = ""
    elif ext == "pdf":
        pdf_features = _extract_pdf_features(resolved, max_chars=max_chars)
        sample = str(pdf_features.get("text_sample", "") or "")
        page_count_hint = int(pdf_features.get("page_count_hint", 0) or 0)
        char_density_hint = float(pdf_features.get("char_density_hint", 0.0) or 0.0)
        image_ratio_hint = float(pdf_features.get("image_ratio_hint", 0.0) or 0.0)
        ocr_confidence_hint = float(pdf_features.get("ocr_confidence_hint", 0.0) or 0.0)
        metadata = dict(pdf_features.get("metadata", {}) or {})
        broken_fonts = detect_broken_fonts(resolved)
        if broken_fonts:
            metadata["broken_fonts"] = broken_fonts

    heading_density = sample.count("\n#") / max(len(sample), 1)
    table_density = (sample.count("|") + sample.count("\t")) / max(len(sample), 1)
    citation_density = len(re.findall(r"\[[0-9]+\]|\([A-Za-z]+,\s*\d{4}\)", sample)) / max(len(sample), 1)
    code_density = sample.count("```") / max(len(sample), 1)

    features = DocumentFeatures(
        path=resolved,
        extension=ext,
        mime_type=mime,
        file_size_bytes=size,
        text_sample=sample,
        page_count_hint=page_count_hint,
        char_density_hint=char_density_hint,
        heading_density=heading_density,
        table_density=table_density,
        image_ratio_hint=image_ratio_hint,
        citation_density=citation_density,
        code_block_density=code_density,
        ocr_confidence_hint=ocr_confidence_hint,
        metadata=metadata,
    )

    logger.debug("document_features_detected", path=resolved, extension=ext, mime_type=mime)
    return features
