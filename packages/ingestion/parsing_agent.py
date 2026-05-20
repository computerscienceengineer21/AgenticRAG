"""Parsing agent: ``List[Document]`` in → ``List[Document]`` out.

Input documents must set ``source`` or ``metadata["path"]`` to a filesystem path to read.

**Default behavior (no user hints):** the agent infers ``document_shape`` and ``parse_priority``
from the path extension and a small PDF sample (``pypdf``) when needed, then picks a registry
strategy aimed at **accuracy / best practical extraction**. Optional hints in ``metadata`` or
``AgentInput.parameters`` still override or steer the tree when present:

- ``document_shape`` (or legacy ``content_kind`` / ``content_type``): ``text_heavy`` |
  ``table_heavy`` | ``mix`` | ``structured`` (also accepts ``markdown_text`` / ``plain_text`` →
  text_heavy, ``tabular`` → table_heavy, ``mixed_text_table`` → mix, ``layout`` → structured).
- ``parse_priority``: ``speed`` | ``accuracy`` | ``no_java`` | ``balanced`` | ``vision`` |
  ``accuracy_max`` | ``table_accuracy`` | ``perfect_layout`` | ``drop_tables`` (synonyms
  like ``maximum_speed`` are normalized).
- ``is_pdf_digital`` / ``is_scanned_pdf``: booleans when known; otherwise PDFs are heuristically
  classified as textual vs scanned.
- ``use_composite``: when ``True`` on normal PDF ``mix`` + table focus, prefer ``composite_pdf_mix``
  (Tika/Unstructured body + pdfplumber/Unstructured tables).

If ``parameters["strategy"]`` is set, that registry key is used and the tree is skipped.
"""

from __future__ import annotations

import os
import structlog
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Document

logger = structlog.get_logger(__name__)

# --- Input: only List[Document] ---

_DOC_METADATA_NOT_HINTS = frozenset(
    {
        "decision_path",
        "resolved_parser_registry_key",
        "parser_strategy",
        "chunking_hint",
        "output_format",
        "preferred_chunker",
    }
)


@dataclass(frozen=True)
class ResolvedFileTask:
    """Single file to parse plus merged routing hints."""

    path: str
    hints: Dict[str, Any]


def _merge_hints(base: Mapping[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(base)
    for k, v in extra.items():
        if v is not None:
            out[k] = v
    return out


def _extension_from_path(path: str) -> str:
    return os.path.splitext(path)[1].lower().lstrip(".")


def expand_parsing_tasks(
    data: Union[List[Document], Document],
    parameters: Mapping[str, Any],
) -> List[ResolvedFileTask]:
    """Normalize input to per-file tasks. ``data`` must be a ``Document`` or non-empty ``List[Document]``."""
    base_hints = {
        k: v
        for k, v in parameters.items()
        if k not in ("strategy", "chunk_size", "overlap")
    }

    def one(doc: Document) -> ResolvedFileTask:
        path = doc.source or (
            doc.metadata.get("path") if isinstance(doc.metadata.get("path"), str) else None
        )
        if not path or not str(path).strip():
            raise ValueError("Each Document must set `source` or metadata['path'] to the file path to parse")
        doc_hints = {
            k: v
            for k, v in doc.metadata.items()
            if k not in _DOC_METADATA_NOT_HINTS and v is not None
        }
        merged = _merge_hints(base_hints, doc_hints)
        return ResolvedFileTask(path=str(path), hints=merged)

    if isinstance(data, Document):
        return [one(data)]
    if isinstance(data, list):
        if not data:
            raise ValueError("Parsing input must be a non-empty list of Document instances")
        out: List[ResolvedFileTask] = []
        for item in data:
            if not isinstance(item, Document):
                raise ValueError(f"Expected Document, got {type(item).__name__}")
            out.append(one(item))
        return out
    raise ValueError("Parsing input must be a Document or a non-empty list of Document instances")


def _norm(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    x = str(s).strip().lower().replace(" ", "_")
    return x or None


def _pdf_text_density_sample(path: str, max_pages: int = 5) -> Tuple[int, int]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return 0, 0
    try:
        reader = PdfReader(path)
        total = 0
        n = min(len(reader.pages), max_pages)
        for i in range(n):
            page = reader.pages[i]
            text = page.extract_text() or ""
            total += len(text.strip())
        return total, n
    except Exception:
        return 0, 0


def _infer_pdf_textual(path: str, hints: Dict[str, Any]) -> Tuple[bool, str]:
    if hints.get("is_scanned_pdf") is True:
        return False, "forced_scanned"
    if hints.get("is_pdf_digital") is True:
        return True, "forced_textual"
    if hints.get("is_pdf_digital") is False:
        return False, "forced_not_digital"
    chars, pages = _pdf_text_density_sample(path)
    if pages == 0:
        return False, "unreadable_pdf"
    avg = chars / max(pages, 1)
    return (avg >= 40, f"heuristic_avg_{avg:.1f}")


def _has_explicit_shape_hint(hints: Mapping[str, Any]) -> bool:
    return bool(
        _norm(hints.get("document_shape"))
        or _norm(hints.get("content_kind"))
        or _norm(hints.get("content_type"))
    )


def _has_explicit_parse_priority_hint(hints: Mapping[str, Any]) -> bool:
    return bool(
        _norm(hints.get("parse_priority"))
        or _norm(hints.get("what_matters"))
        or _norm(hints.get("priority"))
    )


def _infer_pdf_content_shape(path: str, max_pages: int = 8) -> str:
    """Infer ``text_heavy`` | ``table_heavy`` | ``mix`` from extractable text (digital PDFs)."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        n = min(len(reader.pages), max_pages)
    except Exception:
        return "text_heavy"
    lines_many_tabs = 0
    lines_many_pipes = 0
    total_lines = 0
    for i in range(n):
        text = reader.pages[i].extract_text() or ""
        for line in text.splitlines():
            total_lines += 1
            if line.count("\t") >= 2:
                lines_many_tabs += 1
            if line.count("|") >= 3:
                lines_many_pipes += 1
    if total_lines == 0:
        return "text_heavy"
    tab_ratio = lines_many_tabs / total_lines
    pipe_ratio = lines_many_pipes / total_lines
    if tab_ratio >= 0.20 or lines_many_tabs >= 40:
        return "table_heavy"
    if tab_ratio >= 0.06 or lines_many_tabs >= 12 or pipe_ratio >= 0.05 or lines_many_pipes >= 15:
        return "mix"
    return "text_heavy"


def _infer_document_shape_auto(path: str, ext: str, hints: Dict[str, Any]) -> str:
    """Shape when user did not supply ``document_shape`` / ``content_kind`` / ``content_type``."""
    if ext in ("csv", "xls", "xlsx"):
        return "table_heavy"
    if ext in ("json", "xml"):
        return "structured"
    if ext in ("txt", "text", "log", "md", "markdown"):
        return "text_heavy"
    if ext in ("doc", "docx", "html", "htm", "xhtml"):
        return "mix"
    if ext == "pdf" or _norm(hints.get("file_format")) == "pdf":
        textual, _ = _infer_pdf_textual(path, hints)
        if not textual:
            return "mix"
        return _infer_pdf_content_shape(path)
    return "text_heavy"


def _infer_automatic_routing_hints(path: str, hints: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Fill ``document_shape`` and ``parse_priority`` when absent so routing works from paths alone.

    Defaults to ``parse_priority=accuracy`` (best-quality branch in the decision tree).
    """
    out = dict(hints)
    trace: List[str] = []
    ext = _norm(out.get("file_format")) or _extension_from_path(path)
    if not _has_explicit_shape_hint(out):
        shape = _infer_document_shape_auto(path, ext, out)
        out["document_shape"] = shape
        trace.append(f"auto inferred document_shape={shape}")
    if not _has_explicit_parse_priority_hint(out):
        out["parse_priority"] = "accuracy"
        trace.append("auto inferred parse_priority=accuracy")
    return out, trace


def _default_document_shape(ext: str, hints: Dict[str, Any]) -> str:
    """Return ``text_heavy`` | ``table_heavy`` | ``mix`` | ``structured`` | ``empty``."""
    explicit = _norm(hints.get("document_shape")) or _norm(hints.get("content_kind")) or _norm(
        hints.get("content_type")
    )
    if explicit in (
        "text_heavy",
        "markdown_text",
        "markdown",
        "plain_text",
        "plain",
        "tabular",
        "table",
        "table_heavy",
        "mix",
        "mixed_text_table",
        "text_and_table",
        "structured",
        "layout",
        "layout_based",
        "empty",
    ):
        if explicit in ("markdown", "markdown_text", "plain", "plain_text"):
            return "text_heavy"
        if explicit in ("table", "tabular"):
            return "table_heavy"
        if explicit in ("mixed_text_table", "text_and_table"):
            return "mix"
        if explicit in ("layout", "layout_based", "structured"):
            return "structured"
        if explicit == "empty":
            return "empty"
        return explicit  # text_heavy, table_heavy, mix
    if ext in ("md", "markdown"):
        return "text_heavy"
    if ext in ("csv", "xls", "xlsx"):
        return "table_heavy"
    if ext in ("json", "xml"):
        return "structured"
    if ext in ("txt", "text", "log"):
        return "text_heavy"
    return "text_heavy"


def _parse_priority(hints: Dict[str, Any]) -> str:
    p = _norm(hints.get("parse_priority")) or _norm(hints.get("what_matters")) or _norm(
        hints.get("priority")
    )
    if p in (
        "speed",
        "maximum_speed",
        "max_speed",
        "fast",
        "drop_tables",
        "lossy",
    ):
        return "speed" if p != "drop_tables" else "drop_tables"
    if p in ("no_java", "no_java_server", "python_only"):
        return "no_java"
    if p in ("balanced", "balanced_speed_accuracy", "ocr_balanced"):
        return "balanced"
    if p in ("vision", "vision_ocr", "sarvam"):
        return "vision"
    if p in ("accuracy_max", "max_accuracy", "accuracy_detection"):
        return "accuracy_max"
    if p in ("table_accuracy", "tables", "table"):
        return "table_accuracy"
    if p in ("perfect_layout", "perfect_structure", "layout"):
        return "perfect_layout"
    if p in ("accuracy", "accurate"):
        return "accuracy"
    return "accuracy"


def _is_office_or_web_doc(ext: str) -> bool:
    return ext in ("doc", "docx", "html", "htm", "xhtml", "md", "markdown")


def decide_parsing_strategy(path: str, hints: Optional[dict[str, Any]] = None) -> Tuple[str, List[str]]:
    """
    Mermaid decision tree → registry parsing key (``register_strategies.py``).

    With no routing hints, infers ``document_shape`` and ``parse_priority`` from the file
    (extension + light PDF inspection) and chooses an accuracy-oriented parser.
    """
    hints = dict(hints or {})
    hints, inferred = _infer_automatic_routing_hints(path, hints)
    path_ff = _norm(hints.get("file_format"))
    ext = path_ff or _extension_from_path(path)
    decision: List[str] = [f"file={path}", f"extension={ext or 'none'}", *inferred]
    shape = _default_document_shape(ext, hints)
    pri = _parse_priority(hints)
    decision.append(f"shape={shape},parse_priority={pri}")

    if shape == "empty" or _file_empty(path):
        decision.append("leaf=unstructured_empty")
        return "unstructured", decision

    # --- PDF ---
    if ext == "pdf" or path_ff == "pdf":
        textual, treason = _infer_pdf_textual(path, hints)
        decision.append(f"branch=pdf,textual={textual}({treason})")

        if textual:
            # Normal PDF
            if shape == "text_heavy":
                if pri in ("speed", "drop_tables"):
                    decision.append("leaf=E11_tika")
                    return "tika_parser", decision
                if pri == "no_java":
                    decision.append("leaf=E12_unstructured_fast")
                    return "unstructured_fast", decision
                decision.append("leaf=E12_unstructured_fast_default")
                return "unstructured_fast", decision

            if shape == "table_heavy":
                if pri in ("speed", "drop_tables"):
                    decision.append("leaf=E21_tika")
                    return "tika_parser", decision
                decision.append("leaf=E22_pdfplumber")
                return "pdfplumber", decision

            if shape == "mix":
                if pri in ("speed", "drop_tables"):
                    decision.append("leaf=E31_tika")
                    return "tika_parser", decision
                if pri == "table_accuracy":
                    if hints.get("use_composite") is True:
                        decision.append("leaf=E32_composite_pdf_mix")
                        return "composite_pdf_mix", decision
                    decision.append("leaf=E32_pdfplumber")
                    return "pdfplumber", decision
                if pri == "perfect_layout":
                    decision.append("leaf=E33_unstructured_hi_res")
                    return "unstructured_hi_res", decision
                if hints.get("use_composite") is not False and pri == "accuracy":
                    decision.append("leaf=E32_composite_default")
                    return "composite_pdf_mix", decision
                decision.append("leaf=E33_unstructured_hi_res_fallback")
                return "unstructured_hi_res", decision

            # structured / complex
            if pri in ("speed", "drop_tables", "lossy"):
                decision.append("leaf=E41_tika")
                return "tika_parser", decision
            decision.append("leaf=E42_unstructured_hi_res")
            return "unstructured_hi_res", decision

        # Scanned PDF
        if shape == "text_heavy":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=F11_tika")
                return "tika_parser", decision
            if pri == "balanced":
                decision.append("leaf=F12_pytesseract")
                return "pytesseract", decision
            if pri == "vision":
                decision.append("leaf=F13_sarvam_vision")
                return "sarvam_vision", decision
            decision.append("leaf=F14_unstructured_hi_res")
            return "unstructured_hi_res", decision

        if shape == "table_heavy":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=F21_tika")
                return "tika_parser", decision
            decision.append("leaf=F22_unstructured_hi_res")
            return "unstructured_hi_res", decision

        if shape == "mix":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=F31_tika")
                return "tika_parser", decision
            if pri == "balanced":
                decision.append("leaf=F32_pytesseract")
                return "pytesseract", decision
            decision.append("leaf=F33_unstructured_hi_res")
            return "unstructured_hi_res", decision

        if shape == "structured":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=F41_tika")
                return "tika_parser", decision
            decision.append("leaf=F42_unstructured_hi_res")
            return "unstructured_hi_res", decision

        decision.append("leaf=scanned_pdf_default")
        return "unstructured_hi_res", decision

    # --- Non-PDF: DOCX / HTML / MD (tree branch C / office-web) ---
    if _is_office_or_web_doc(ext):
        decision.append("branch=docx_html_md")
        if shape == "text_heavy":
            if pri in ("speed", "drop_tables"):
                if ext in ("md", "markdown", "html", "htm", "xhtml"):
                    decision.append("leaf=C11_marker_txt")
                    return "marker_txt", decision
                decision.append("leaf=C11_tika_docx_speed")
                return "tika_parser", decision
            decision.append("leaf=C12_unstructured_fast")
            return "unstructured_fast", decision

        if shape == "table_heavy":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=C21_tika")
                return "tika_parser", decision
            decision.append("leaf=C22_unstructured")
            return "unstructured", decision

        if shape == "mix":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=C31_tika")
                return "tika_parser", decision
            decision.append("leaf=C32_unstructured")
            return "unstructured", decision

        if shape == "structured":
            if pri in ("speed", "drop_tables"):
                decision.append("leaf=C41_tika")
                return "tika_parser", decision
            decision.append("leaf=C42_unstructured_hi_res")
            return "unstructured_hi_res", decision

        decision.append("leaf=office_fallback_unstructured")
        return "unstructured", decision

    # --- Plain text ---
    if ext in ("txt", "text", "log"):
        decision.append("branch=txt")
        decision.append("leaf=marker_txt_speed_path")
        return "marker_txt", decision

    # --- CSV / XLS / XLSX ---
    if ext in ("csv", "xls", "xlsx"):
        decision.append("branch=tabular_files")
        return "pandas_parser", decision + ["leaf=pandas_parser"]

    # --- JSON / XML ---
    if ext in ("json", "xml"):
        decision.append("branch=json_xml")
        if shape == "structured" and pri in ("speed", "drop_tables"):
            return "tika_parser", decision + ["leaf=json_xml_tika_speed"]
        if shape == "structured" and pri in ("accuracy_max", "perfect_layout"):
            return "unstructured_hi_res", decision + ["leaf=json_xml_hi_res"]
        return "json_parser", decision + ["leaf=json_parser"]

    decision.append("branch=fallback")
    return "unstructured", decision + ["leaf=unstructured_fallback"]


def _file_empty(path: str) -> bool:
    try:
        return os.path.getsize(path) == 0
    except OSError:
        return False


class ParsingAgent(BaseAgent):
    """
    Parses ``List[Document]`` (path in ``source`` or ``metadata["path"]``) into new
    ``List[Document]`` with extracted ``content``.

    With only paths and empty metadata, the agent **infers** document shape and uses an
    **accuracy-first** parse priority, then runs the matching parsing strategy from the registry.
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        capabilities = [
            AgentCapability(
                name="document_parsing",
                supported_tasks=["parse_pdf", "parse_docx", "parse_html", "ocr"],
            )
        ]
        super().__init__(
            name="ParsingAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )
        self.strategy_registry = strategy_registry

    @trace_agent()
    @trace_agent()
    async def _resolve_strategy_name(self, input_data: AgentInput, path: str, hints: Dict[str, Any]) -> tuple[str, List[str]]:
        forced = input_data.parameters.get("strategy")
        if forced:
            return str(forced), [f"forced_strategy={forced}"]
        return decide_parsing_strategy(path, hints)

    def _strategy_config(self, input_data: AgentInput, task_hints: Dict[str, Any]) -> Dict[str, Any]:
        merged: Dict[str, Any] = {**input_data.parameters, **task_hints}
        merged.pop("strategy", None)
        return merged

    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        self.logger.info("parsing_started")
        try:
            tasks = expand_parsing_tasks(input_data.data, input_data.parameters)
        except ValueError as e:
            return AgentResult(success=False, data=None, error=str(e))

        all_docs: List[Document] = []
        strategies_used: List[str] = []
        traces: List[List[str]] = []

        for task in tasks:
            strategy_name, decision_path = await self._resolve_strategy_name(input_data, task.path, task.hints)
            strategies_used.append(strategy_name)
            traces.append(decision_path)
            try:
                strategy_class = self.strategy_registry.get_strategy("parsing", strategy_name)
            except KeyError:
                return AgentResult(
                    success=False,
                    data=None,
                    error=f"Parsing strategy '{strategy_name}' not found in registry",
                )
            config = self._strategy_config(input_data, task.hints)
            strategy = strategy_class(config=config)
            try:
                documents = await strategy.execute(task.path, context)
            except Exception as e:
                self.logger.error("parsing_failed", path=task.path, strategy=strategy_name, error=str(e))
                return AgentResult(success=False, data=None, error=str(e))
            for doc in documents:
                doc.metadata.setdefault("decision_path", decision_path)
                doc.metadata.setdefault("resolved_parser_registry_key", strategy_name)
            all_docs.extend(documents)

        return AgentResult(
            success=True,
            data=all_docs,
            metadata={
                "strategies": strategies_used,
                "decision_paths": traces,
                "num_source_files": len(tasks),
                "num_documents": len(all_docs),
            },
        )

    @trace_ingestion()
    async def parse(
        self,
        documents: List[Document],
        strategy: Optional[str] = None,
        context: Optional[ExecutionContext] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Parse a list of input ``Document`` rows into new parsed ``Document`` instances."""
        context = context or ExecutionContext()
        params: Dict[str, Any] = dict(kwargs)
        if strategy is not None:
            params["strategy"] = strategy
        result = await self.execute(AgentInput(data=documents, parameters=params), context)
        if not result.success:
            raise RuntimeError(f"Parsing failed: {result.error}")
        return result.data
