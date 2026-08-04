"""Generation strategy implementations."""

from abc import ABC, abstractmethod
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from packages.core.context import ExecutionContext
from packages.core.step_details import kv_section, record_step_detail, text_section
from packages.core.strategies.base import Strategy
from packages.ingestion.utils.locators import is_word_document
from packages.ingestion.utils.html_extraction import extract_links_from_markdown
from packages.observability.attributes import SpanAttributes
from packages.shared.link_intent import query_requests_links
from packages.shared.types import Chunk, GenerationResult

# Keep currency, math, and sub/superscript symbols identical to the source passages.
_SYMBOL_PRESERVATION_INSTRUCTION = (
    "Preserve all symbols and notation exactly as written in the context, including "
    "currency ($, ₹, €, £, ¥), Greek and math symbols (σ, δ, ε), and sub/superscripts "
    "(H₂O, x²). Do not transliterate, spell out, or otherwise change them. "
    "When stating a monetary amount, place the currency symbol immediately before the "
    "number (e.g. ₹408.88 billion, not 408.88 billion ₹), and never use a backtick (`) "
    "in place of a currency symbol."
)

_CHUNK_ID_TOKEN = (
    r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|chunk-\d+)"
)

# Markdown links are matched first so their label/url is never rewritten.
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")

# [id], [chunk: id], [id, id] — the same shapes the model copies out of the
# context block, where every passage is labelled with its chunk id.
_BRACKETED_CHUNK_ID_RE = re.compile(
    rf"\[\s*(?:(?:chunk|source|doc|document|id)s?\s*[:#]?\s*)?"
    rf"{_CHUNK_ID_TOKEN}(?:\s*[,;|]\s*{_CHUNK_ID_TOKEN})*\s*\]",
    re.IGNORECASE,
)
_PARENTHESIZED_CHUNK_ID_RE = re.compile(
    rf"\(\s*(?:(?:chunk|source|doc|document|id)s?\s*[:#]?\s*)?"
    rf"{_CHUNK_ID_TOKEN}(?:\s*[,;|]\s*{_CHUNK_ID_TOKEN})*\s*\)",
    re.IGNORECASE,
)
_BARE_CHUNK_ID_RE = re.compile(_CHUNK_ID_TOKEN, re.IGNORECASE)

_RESPONSE_STYLE_INSTRUCTIONS = {
    "concise": (
        "RESPONSE MODE: CONCISE. Lead with the exact answer. Use no more than three "
        "short sentences unless the user explicitly requests a list or steps. Omit "
        "background, examples, implications, and repetition unless essential."
    ),
    "comprehensive": (
        "RESPONSE MODE: DETAILED. Lead with the exact answer, then add relevant "
        "supporting context from the provided sources: explanation, key evidence, "
        "relationships, and caveats or implications when available. Normally use at "
        "least two short paragraphs or a compact list when the sources support it. "
        "Do not stop at a one-line answer when additional relevant context exists, "
        "and never invent padding."
    ),
    # Voice-only override: the slang applies to the connective tissue, never to
    # the facts. The hard limits below exist because a casual register is exactly
    # where a model is most tempted to round numbers off or hype up a gap in the
    # context.
    "genz": (
        "RESPONSE MODE: GEN Z. Same facts, different voice. Lead with the answer, "
        "then keep it to three or four sentences. Write like you are texting a "
        "friend who asked: casual, high energy, lowercase-leaning, and use current "
        "slang naturally (no cap, lowkey, fr, tbh, bet, vibes, ate, slaps, mid, "
        "sus, iykyk, deadass, it's giving). Use one or two slang terms per "
        "sentence at most and never force one where plain words read better. "
        "At most one or two emoji. "
        "HARD LIMITS: never change the substance. Names, numbers, dates, and "
        "quantities stay exactly as the sources state them — do not round, "
        "approximate, or dramatise them. If the context does not cover the "
        "question, say so plainly in the same casual voice; do not hype over a "
        "gap or guess to keep the energy up."
    ),
}


# A filtered question answered without its filter is a wrong answer, not a verbose
# one. Models tend to list everything they found and let the reader sort it out, and
# the DETAILED style's "add supporting context" pushes further in that direction.
_ANSWER_SCOPE_INSTRUCTION = (
    "Answer the question that was asked, and only that:\n"
    "- When the question sets a condition — \"two or more\", \"after 2020\", "
    "\"top three\" — include only items that satisfy it. Items that fail the "
    "condition are not supporting context; including them makes the answer wrong.\n"
    "- When the question asks which or who over a set, say how many qualify.\n"
    "- If nothing satisfies the condition, say so plainly and stop there.\n"
    "- Never say the sources are insufficient and then answer anyway. If you can "
    "identify even one qualifying item, say what you found and what is still missing."
)


class GenerationStrategy(Strategy[dict[str, Any], GenerationResult]):
    """
    Abstract base class for generation strategies.

    Generation strategies convert a query plus retrieved context into a final
    response.
    """

    @abstractmethod
    async def execute(
        self,
        input_data: dict[str, Any],
        context: ExecutionContext,
    ) -> GenerationResult:
        """
        Generate a response from the provided query and context.

        Args:
            input_data: Query and retrieved context payload
            context: Execution context

        Returns:
            Final generation result
        """
        raise NotImplementedError

    def _validate_query(self, input_data: dict[str, Any]) -> str:
        """Validate and return the query string from strategy input."""
        query = input_data.get("query")
        if not query or not isinstance(query, str):
            raise ValueError("Generation input must include a non-empty 'query' string")
        return query

    def _record_generation_step_detail(
        self,
        context: ExecutionContext | None,
        *,
        query: str,
        system_prompt: str,
        prompt: str,
        context_block: str,
        chunks: List[Chunk],
        result: GenerationResult,
    ) -> None:
        """Publish the prompt and its inputs to the Execution Inspector.

        The prompt is a local here and reaches nothing else the UI can read — the
        tracing path only writes it to OpenTelemetry spans, and
        ``GenerationResult.metadata`` never carried it. ``context_block`` is
        recorded rather than the chunk list because the block is what the model
        actually saw after the character budget in
        :meth:`_build_context_block` truncated the evidence.
        """
        metadata = dict(result.metadata or {})
        record_step_detail(
            context,
            agent_name="GenerationAgent",
            sections=[
                kv_section(
                    "Model",
                    {
                        "Model": metadata.get("model") or getattr(self, "model", None),
                        "Strategy": self.name,
                        "Provider": "ollama",
                        "Temperature": metadata.get("temperature"),
                        "Context chunks": len(chunks),
                        "Context budget": getattr(self, "max_context_chars", None),
                        "Context characters sent": len(context_block or ""),
                        "Confidence": metadata.get("confidence"),
                        "Missing information": metadata.get("missing_information"),
                        "Citations": len(result.citations or []),
                    },
                ),
                text_section("Question", query),
                text_section("System prompt", system_prompt),
                text_section("User prompt", prompt),
                text_section("Context block sent to the model", context_block),
                text_section("Answer", result.text),
            ],
        )

    @staticmethod
    def _normalize_response_style(value: Any) -> str:
        """Return a supported response style, defaulting safely to concise."""
        style = str(value or "concise").strip().lower()
        return style if style in _RESPONSE_STYLE_INSTRUCTIONS else "concise"

    def _response_style_instruction(self, value: Any) -> str:
        """Return the system-prompt instruction for the requested response style."""
        return _RESPONSE_STYLE_INSTRUCTIONS[self._normalize_response_style(value)]

    def _normalize_context(self, raw_context: Any) -> List[Chunk]:
        """Normalize raw context into Chunk objects."""
        chunks: List[Chunk] = []

        for idx, item in enumerate(raw_context or []):
            if isinstance(item, Chunk):
                chunks.append(item)
                continue

            if isinstance(item, dict):
                chunks.append(
                    Chunk(
                        id=item.get("id", f"chunk-{idx}"),
                        content=item.get("content", ""),
                        document_id=item.get("document_id", "unknown"),
                        chunk_index=item.get("chunk_index", idx),
                        metadata=item.get("metadata", {}),
                    )
                )
                continue

            if isinstance(item, str):
                chunks.append(
                    Chunk(
                        id=f"chunk-{idx}",
                        content=item,
                        document_id="unknown",
                        chunk_index=idx,
                        metadata={},
                    )
                )

        return [chunk for chunk in chunks if chunk.content.strip()]

    @staticmethod
    def _optional_int(value: Any) -> Optional[int]:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _format_excerpt(content: str) -> str:
        """Return full chunk text as a single line for API citations."""
        return " ".join(content.split())

    @staticmethod
    def _to_plain_text(text: str) -> str:
        """Strip common markdown emphasis markers from LLM output."""
        if not text:
            return text
        plain = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        plain = re.sub(r"__(.+?)__", r"\1", plain)
        return plain.strip()

    @staticmethod
    def _strip_source_link_footers(text: str) -> str:
        """Remove trailing Sources:/Source links:/References: footers only.

        In-answer markdown links and URLs are preserved.
        """
        if not text:
            return text

        cleaned = re.sub(
            r"\n+\s*(?:sources?|source links?|references?)\s*:\s*\n(?:[ \t]*[-*•].*\n?)+",
            "\n",
            text,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _document_display_name(chunk: Chunk) -> str:
        """Return the human-readable document name for a chunk."""
        meta = chunk.metadata or {}
        for key in ("title", "document_title"):
            value = meta.get(key)
            if value and str(value).strip():
                return str(value).strip()
        for key in ("filename", "source"):
            value = meta.get(key)
            if value and str(value).strip():
                name = os.path.basename(str(value).strip().rstrip("/"))
                if name:
                    return name
        return str(chunk.document_id or "").strip() or "the source document"

    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _chunk_locator_label(cls, chunk: Chunk) -> str:
        """Render a chunk as a citation a reader can actually check.

        A chunk id identifies a passage to the system and tells the reader nothing.
        Every chunk already carries locator metadata — page range for paginated
        formats, line range for Word documents, which have no pages — and that is
        what lets someone open the source and verify the claim.

        Degrades to the document name alone when no locator survived ingestion, so
        the reference is never worse than it was.
        """
        name = cls._document_display_name(chunk)
        meta = chunk.metadata or {}
        filename = meta.get("filename") or meta.get("source")
        source = meta.get("source")

        if is_word_document(
            str(filename) if filename else None,
            str(source) if source else None,
        ):
            start, end, unit = meta.get("line_start"), meta.get("line_end"), "l."
        else:
            start, end, unit = meta.get("page_start"), meta.get("page_end"), "p."
            if start is None:
                # Unpaginated source (HTML, plain text): lines are the best locator.
                start, end, unit = meta.get("line_start"), meta.get("line_end"), "l."

        start_i, end_i = cls._as_int(start), cls._as_int(end)
        if start_i is None:
            return name
        if end_i is not None and end_i != start_i:
            return f"{name} {unit} {start_i}-{end_i}"
        return f"{name} {unit} {start_i}"

    @classmethod
    def _substitute_chunk_ids(cls, segment: str, names: Dict[str, str]) -> str:
        """Rewrite chunk-id references in a link-free segment of answer text."""

        def _rendered_names(matched: str) -> List[str]:
            rendered: List[str] = []
            for chunk_id in _BARE_CHUNK_ID_RE.findall(matched):
                name = names.get(chunk_id.lower())
                if name and name not in rendered:
                    rendered.append(name)
            return rendered

        def _wrapped(open_char: str, close_char: str):
            def _replace(match: "re.Match[str]") -> str:
                rendered = _rendered_names(match.group(0))
                # Ids with no matching chunk are hallucinated or out of context;
                # dropping the marker is better than surfacing a raw id.
                if not rendered:
                    return ""
                return f"{open_char}{', '.join(rendered)}{close_char}"

            return _replace

        segment = _BRACKETED_CHUNK_ID_RE.sub(_wrapped("[", "]"), segment)
        segment = _PARENTHESIZED_CHUNK_ID_RE.sub(_wrapped("(", ")"), segment)
        return _BARE_CHUNK_ID_RE.sub(
            lambda match: names.get(match.group(0).lower(), ""),
            segment,
        )

    def _replace_chunk_ids_with_document_names(
        self,
        text: str,
        chunks: Optional[List[Chunk]],
    ) -> str:
        """Swap chunk ids the model echoed into the answer for source locators.

        The context block labels each passage with its chunk id, so the model
        can reference one in prose. Readers need a citation they can open and
        check — document name plus page or line — and rewriting here keeps the
        prompts, and therefore accuracy, untouched.
        """
        if not text or not _BARE_CHUNK_ID_RE.search(text):
            return text

        names = {
            chunk.id.lower(): self._chunk_locator_label(chunk)
            for chunk in (chunks or [])
            if chunk.id
        }

        # Markdown links are copied through verbatim; only the text between
        # them is rewritten, so [label](url) can never be mangled.
        parts: List[str] = []
        position = 0
        for link in _MARKDOWN_LINK_RE.finditer(text):
            parts.append(self._substitute_chunk_ids(text[position:link.start()], names))
            parts.append(link.group(0))
            position = link.end()
        parts.append(self._substitute_chunk_ids(text[position:], names))
        cleaned = "".join(parts)

        # Tidy the punctuation and whitespace left behind by dropped markers.
        cleaned = re.sub(r"\(\s*\)|\[\s*\]", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _finalize_answer_text(
        self,
        text: str,
        *,
        allow_links: bool = False,
        chunks: Optional[List[Chunk]] = None,
    ) -> str:
        """Normalize answer text, drop source-link footers, name the documents.

        In-answer links are always preserved. ``allow_links`` is kept for
        call-site compatibility and currently unused. Pass ``chunks`` so chunk
        ids in the text can be resolved to their document names.
        """
        _ = allow_links
        cleaned = self._strip_source_link_footers(self._to_plain_text(text))
        return self._replace_chunk_ids_with_document_names(cleaned, chunks)

    def _build_citations(
        self,
        chunks: List[Chunk],
        source_chunk_ids: List[str],
        *,
        include_links: bool = False,
    ) -> List[Dict[str, Any]]:
        """Build structured citation objects for cited source chunks."""
        cited_ids = set(source_chunk_ids)
        citations: List[Dict[str, Any]] = []

        for chunk in chunks:
            if chunk.id not in cited_ids:
                continue
            meta = chunk.metadata or {}
            filename = meta.get("filename") or meta.get("source")
            source = meta.get("source")
            citation: Dict[str, Any] = {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "filename": str(filename) if filename else None,
                "line_start": self._optional_int(meta.get("line_start")),
                "line_end": self._optional_int(meta.get("line_end")),
                "excerpt": self._format_excerpt(chunk.content) if chunk.content else None,
            }
            if is_word_document(
                str(filename) if filename else None,
                str(source) if source else None,
            ):
                citation["char_start"] = self._optional_int(meta.get("char_start"))
                citation["char_end"] = self._optional_int(meta.get("char_end"))
            else:
                citation["page_start"] = self._optional_int(meta.get("page_start"))
                citation["page_end"] = self._optional_int(meta.get("page_end"))

            links = meta.get("links")
            if not isinstance(links, list) or not links:
                links = extract_links_from_markdown(chunk.content or "")
            if include_links and links:
                citation["links"] = links
            if include_links:
                source_url = meta.get("source_url") or meta.get("page_url") or meta.get("canonical_url")
                if source_url:
                    citation["source_url"] = str(source_url)
            citations.append(citation)

        return citations

    def _build_context_block(
        self,
        chunks: List[Chunk],
        max_context_chars: int,
        include_source: bool = False,
    ) -> str:
        """Format chunks into a bounded prompt context block."""
        parts: List[str] = []
        total_chars = 0

        for chunk in chunks:
            if include_source:
                source = chunk.metadata.get("source") or chunk.document_id
                piece = f"[{chunk.id} | {source}] {chunk.content.strip()}\n"
            else:
                piece = f"[{chunk.id}] {chunk.content.strip()}\n"

            if total_chars + len(piece) > max_context_chars:
                break

            parts.append(piece)
            total_chars += len(piece)

        return "\n".join(parts)

    @staticmethod
    def _normalize_conversation_history(raw_history: Any) -> List[Dict[str, str]]:
        """Normalize conversation history into compact role/content records."""
        history: List[Dict[str, str]] = []
        for item in raw_history or []:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip()
            content = str(item.get("content") or "").strip()
            if not role or not content:
                continue
            history.append({"role": role, "content": content})
        return history

    def _build_conversation_block(
        self,
        conversation_history: List[Dict[str, str]],
        max_context_chars: int = 4000,
    ) -> str:
        """Format recent conversation turns into a bounded prompt block."""
        parts: List[str] = []
        total_chars = 0
        for message in conversation_history:
            piece = f"{message['role']}: {message['content'].strip()}\n"
            if total_chars + len(piece) > max_context_chars:
                break
            parts.append(piece)
            total_chars += len(piece)
        return "\n".join(parts)

    def _chunk_trace_payload(self, chunks: List[Chunk]) -> List[Dict[str, Any]]:
        """Build a compact chunk payload for Phoenix span attributes."""
        payload: List[Dict[str, Any]] = []
        for chunk in chunks:
            payload.append(
                {
                    "id": chunk.id,
                    "corpus_id": chunk.metadata.get("corpus_id"),
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "source": chunk.metadata.get("source") or chunk.metadata.get("filename") or chunk.document_id,
                    "page_start": chunk.metadata.get("page_start"),
                    "page_end": chunk.metadata.get("page_end"),
                    "line_start": chunk.metadata.get("line_start"),
                    "line_end": chunk.metadata.get("line_end"),
                    "preview": chunk.content[:300],
                }
            )
        return payload

    def _record_generation_context(self, chunks: List[Chunk]) -> None:
        """Attach the exact chunks sent to the LLM on the active generation span."""
        try:
            from opentelemetry import trace as otel_trace

            from packages.observability.manager import get_observability_manager
            from packages.observability.tracing.span_builder import SpanBuilder

            manager = get_observability_manager()
            current_span = otel_trace.get_current_span()
            if not current_span or not current_span.is_recording():
                return

            sb = SpanBuilder(current_span, redactor=manager.redactor)
            sb.set(SpanAttributes.CONTEXT_SELECTED_COUNT, len(chunks))
            sb.set_json(SpanAttributes.CONTEXT_SELECTED_CHUNKS, self._chunk_trace_payload(chunks))
            corpus_ids = sorted({str(chunk.metadata.get("corpus_id")) for chunk in chunks if chunk.metadata.get("corpus_id")})
            document_ids = sorted({str(chunk.document_id) for chunk in chunks if chunk.document_id})
            if corpus_ids:
                sb.set(SpanAttributes.GENERATION_CORPUS_ID, corpus_ids[0])
            if document_ids:
                sb.set_json(SpanAttributes.GENERATION_DOCUMENT_IDS, document_ids[:50])
        except Exception:
            pass

    def _record_generation_response(self, response_text: str) -> None:
        """Attach the final generation response on the active generation span."""
        try:
            from opentelemetry import trace as otel_trace

            from packages.observability.manager import get_observability_manager
            from packages.observability.tracing.span_builder import SpanBuilder

            manager = get_observability_manager()
            current_span = otel_trace.get_current_span()
            if not current_span or not current_span.is_recording():
                return

            sb = SpanBuilder(current_span, redactor=manager.redactor)
            sb.set(SpanAttributes.GENERATION_RESPONSE_TEXT, response_text)
        except Exception:
            pass

    def _build_no_context_result(
        self,
        *,
        text: str,
        model: str,
        temperature: float,
    ) -> GenerationResult:
        """Build a consistent no-context grounded fallback response."""
        return GenerationResult(
            text=text,
            citations=[],
            metadata={
                "strategy": self.name,
                "model": model,
                "temperature": temperature,
                "grounded": True,
                "reason": "no_context",
                "num_chunks": 0,
                "confidence": "low",
                "missing_information": True,
                "source_chunk_ids": [],
                "citations": [],
            },
        )

    @staticmethod
    def _infer_conversation_grounding_metadata(answer: str) -> Dict[str, Any]:
        lowered = (answer or "").strip().lower()
        insufficient_markers = [
            "do not have enough",
            "don't have enough",
            "insufficient",
            "not enough information",
            "does not contain enough information",
            "provided context does not contain information",
        ]
        missing_information = any(marker in lowered for marker in insufficient_markers)
        return {
            "confidence": "low" if missing_information else "medium",
            "missing_information": missing_information,
            "source_chunk_ids": [],
            "document_ids": [],
            "conversation_grounded": True,
        }

    @staticmethod
    def _infer_grounding_metadata(
        answer: str,
        chunks: List[Chunk],
        source_chunk_ids: List[str],
    ) -> Dict[str, Any]:
        """Build consistent grounded-response metadata for unstructured answers."""
        lowered = (answer or "").strip().lower()
        insufficient_markers = [
            "do not have enough",
            "don't have enough",
            "insufficient",
            "not enough information",
            "does not contain enough information",
            "provided context does not contain information",
        ]
        missing_information = not bool(chunks) or any(marker in lowered for marker in insufficient_markers)

        if missing_information:
            confidence = "low"
        elif len(source_chunk_ids) >= 2:
            confidence = "high"
        else:
            confidence = "medium"

        return {
            "confidence": confidence,
            "missing_information": missing_information,
            "source_chunk_ids": source_chunk_ids,
            "corpus_id": next((str(chunk.metadata.get("corpus_id")) for chunk in chunks if chunk.metadata.get("corpus_id")), None),
            "document_ids": sorted({str(chunk.document_id) for chunk in chunks if chunk.document_id}),
        }

    def _ollama_settings(self) -> tuple[str, str, float, int]:
        """Return Ollama connection settings from config/env."""
        model = str(self.config.get("model", os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")))
        base_url = str(self.config.get("base_url", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")))
        temperature = float(self.config.get("temperature", 0.0))
        max_tokens = int(self.config.get("max_tokens", 1024))
        return model, base_url, temperature, max_tokens

    async def _ollama_chat(
        self,
        prompt: str,
        system_prompt: str | None = None,
        chunks: List[Chunk] | None = None,
    ) -> str:
        """Call a local Ollama chat endpoint asynchronously."""
        try:
            import httpx  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("httpx is required for Ollama-backed generation") from exc

        model, base_url, temperature, max_tokens = self._ollama_settings()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["messages"].append({"role": "system", "content": system_prompt})
        payload["messages"].append({"role": "user", "content": prompt})

        url = base_url.rstrip("/") + "/api/chat"
        try:
            from packages.observability.manager import get_observability_manager
        except Exception:
            get_observability_manager = None  # type: ignore[assignment]

        manager = get_observability_manager() if get_observability_manager else None
        if manager is None:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            message = data.get("message") or {}
            return str(message.get("content") or "")

        t0 = time.perf_counter()
        with manager.trace_llm_call(provider="ollama", model=model) as sb:
            if manager.config.tracing.capture_prompts:
                if system_prompt:
                    sb.set(SpanAttributes.LLM_PROMPT_SYSTEM, system_prompt)
                sb.set(SpanAttributes.LLM_PROMPT_USER, prompt)
            if chunks:
                sb.set(SpanAttributes.CONTEXT_SELECTED_COUNT, len(chunks))
                sb.set_json(SpanAttributes.CONTEXT_SELECTED_CHUNKS, self._chunk_trace_payload(chunks))
            sb.set(SpanAttributes.LLM_TEMPERATURE, temperature)
            sb.set(SpanAttributes.LLM_MAX_TOKENS, max_tokens)

            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    data = response.json()

                latency_ms = (time.perf_counter() - t0) * 1000
                sb.set(SpanAttributes.LLM_LATENCY_MS, round(latency_ms, 2))

                prompt_tokens = data.get("prompt_eval_count")
                output_tokens = data.get("eval_count")
                if prompt_tokens is not None:
                    sb.set(SpanAttributes.LLM_TOKENS_INPUT, int(prompt_tokens))
                if output_tokens is not None:
                    sb.set(SpanAttributes.LLM_TOKENS_OUTPUT, int(output_tokens))
                if prompt_tokens is not None and output_tokens is not None:
                    sb.set(SpanAttributes.LLM_TOKENS_TOTAL, int(prompt_tokens) + int(output_tokens))

                if data.get("done_reason"):
                    sb.set(SpanAttributes.LLM_FINISH_REASON, str(data["done_reason"]))

                message = data.get("message") or {}
                content = str(message.get("content") or "")
                if manager.config.tracing.capture_outputs and content:
                    sb.set(SpanAttributes.LLM_RESPONSE_TEXT, content)
                return content
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                sb.set(SpanAttributes.LLM_LATENCY_MS, round(latency_ms, 2))
                sb.set(SpanAttributes.LLM_ERROR, str(exc))
                raise

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        """Best-effort JSON extraction from LLM output."""
        cleaned = text.strip()
        match = re.search(r"```json\s*(.*?)\s*```", cleaned, re.DOTALL)
        if not match:
            match = re.search(r"```\s*(.*?)\s*```", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        cleaned = re.sub(r"//.*", "", cleaned)
        return json.loads(cleaned)

    @staticmethod
    def _resolve_source_chunk_ids(raw_sources: Any, chunks: List[Chunk]) -> List[str]:
        """Map LLM source references to canonical chunk IDs from retrieval."""
        known_ids = {chunk.id for chunk in chunks}
        fallback = [chunk.id for chunk in chunks[:5]]

        if not raw_sources:
            return fallback

        items = raw_sources if isinstance(raw_sources, list) else [raw_sources]
        uuid_in_brackets = re.compile(
            r"\[([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]",
            re.IGNORECASE,
        )
        bare_uuid = re.compile(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
            re.IGNORECASE,
        )

        resolved: List[str] = []
        for item in items:
            text = str(item).strip()
            bracket_match = uuid_in_brackets.search(text)
            if bracket_match:
                chunk_id = bracket_match.group(1)
                if chunk_id in known_ids and chunk_id not in resolved:
                    resolved.append(chunk_id)
                continue
            if bare_uuid.match(text) and text in known_ids and text not in resolved:
                resolved.append(text)
                continue
            for chunk in chunks:
                if chunk.id in resolved:
                    continue
                if text == chunk.id or text in chunk.content or chunk.content[:120] in text:
                    resolved.append(chunk.id)
                    break

        return resolved or fallback


class StandardGeneration(GenerationStrategy):
    """
    Standard natural-language RAG generation strategy.

    Suitable for:
    - Direct question answering
    - Human-readable responses
    - Basic grounded generation
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize standard generation."""
        super().__init__(name="standard", config=config)
        self.model = str(config.get("model", os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")))
        self.temperature = config.get("temperature", 0.2)
        self.max_context_chars = config.get("max_context_chars", 12000)

    async def execute(
        self,
        input_data: dict[str, Any],
        context: ExecutionContext,
    ) -> GenerationResult:
        """Generate a standard grounded response."""
        query = self._validate_query(input_data)
        raw_context = input_data.get("context", [])
        conversation_history = self._normalize_conversation_history(
            input_data.get("conversation_history", [])
        )
        response_style = self._normalize_response_style(input_data.get("response_style"))

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        conversation_block = self._build_conversation_block(conversation_history)
        if not chunks and not conversation_block:
            result = self._build_no_context_result(
                text="I don't have enough information in the retrieved context to answer that.",
                model=self.model,
                temperature=self.temperature,
            )
            self._record_generation_response(result.text)
            return result

        context_block = self._build_context_block(chunks, self.max_context_chars)
        prompt = self._build_prompt(query, context_block, conversation_block)
        allow_links = query_requests_links(query)
        answer = self._finalize_answer_text(
            await self._generate_with_llm(
                prompt,
                chunks,
                allow_markdown_links=allow_links,
                response_style=response_style,
            ),
            allow_links=allow_links,
            chunks=chunks,
        )
        source_chunk_ids = [chunk.id for chunk in chunks[:5]]
        grounding_metadata = (
            self._infer_grounding_metadata(answer, chunks, source_chunk_ids)
            if chunks
            else self._infer_conversation_grounding_metadata(answer)
        )
        result = GenerationResult(
            text=answer,
            citations=source_chunk_ids,
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
                **grounding_metadata,
                "citations": self._build_citations(
                    chunks,
                    source_chunk_ids,
                    include_links=allow_links,
                ),
            },
        )
        self._record_generation_response(result.text)
        self._record_generation_step_detail(
            context,
            query=query,
            system_prompt=self._build_system_prompt(
                allow_markdown_links=allow_links,
                response_style=response_style,
            ),
            prompt=prompt,
            context_block=context_block,
            chunks=chunks,
            result=result,
        )
        return result

    def _build_prompt(self, query: str, context_block: str, conversation_block: str) -> str:
        """Build a grounded RAG prompt."""
        link_instruction = (
            "When the user asks for a link or URL, include the relevant markdown links from the context in your answer."
            if query_requests_links(query)
            else "Do not include URLs or links in your answer unless the user explicitly asked for them."
        )
        return f"""You are a grounded RAG assistant.

Use only the provided sources below to answer the question.
Choose the source that actually matches the question:
- Use retrieved document context for questions about the uploaded material.
- Use conversation history for questions about earlier chat turns or summaries of the chat.
If the available sources do not contain enough information, say so clearly.
Do not invent facts or use outside knowledge.
{link_instruction}
{_ANSWER_SCOPE_INSTRUCTION}
{_SYMBOL_PRESERVATION_INSTRUCTION}

Retrieved document context:
{context_block}

Conversation history:
{conversation_block or "(none)"}

Question:
{query}

Answer:"""

    def _build_system_prompt(
        self,
        *,
        allow_markdown_links: bool,
        response_style: str,
    ) -> str:
        """The system message sent alongside the user prompt.

        Split out of :meth:`_generate_with_llm` so ``execute`` can record the exact
        instruction the model received without duplicating the literal.
        """
        formatting_rule = (
            "You may include markdown links in the form [label](url) when the user asked for links."
            if allow_markdown_links
            else "Respond in plain text only. Do not use markdown formatting (no **, *, #, or code fences)."
        )
        return (
            "You are a grounded RAG assistant. "
            "Answer only from the provided context. "
            "If the context is insufficient, say so explicitly. "
            f"{formatting_rule} "
            f"{self._response_style_instruction(response_style)}"
        )

    async def _generate_with_llm(
        self,
        prompt: str,
        chunks: List[Chunk],
        *,
        allow_markdown_links: bool = False,
        response_style: str = "concise",
    ) -> str:
        """Generate a grounded natural-language response with Ollama."""
        system_prompt = self._build_system_prompt(
            allow_markdown_links=allow_markdown_links,
            response_style=response_style,
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt, chunks=chunks)
        return self._finalize_answer_text(
            response,
            allow_links=allow_markdown_links,
            chunks=chunks,
        ) or (
            "I do not have enough grounded evidence in the retrieved context to answer that."
        )


class StructuredGeneration(GenerationStrategy):
    """
    Structured generation strategy.

    Suitable for:
    - Schema-driven outputs
    - API or agent workflows
    - Consistent machine-readable responses
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize structured generation."""
        super().__init__(name="structured", config=config)
        self.model = str(config.get("model", os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")))
        self.temperature = config.get("temperature", 0.0)
        self.max_context_chars = config.get("max_context_chars", 12000)
        self.output_fields = config.get(
            "output_fields",
            ["answer", "confidence", "missing_information"],
        )

    async def execute(
        self,
        input_data: dict[str, Any],
        context: ExecutionContext,
    ) -> GenerationResult:
        """Generate a structured response."""
        query = self._validate_query(input_data)
        raw_context = input_data.get("context", [])
        conversation_history = self._normalize_conversation_history(
            input_data.get("conversation_history", [])
        )
        response_style = self._normalize_response_style(input_data.get("response_style"))

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        context_block = self._build_context_block(chunks, self.max_context_chars)
        conversation_block = self._build_conversation_block(conversation_history)
        prompt = self._build_prompt(query, context_block, conversation_block)
        allow_links = query_requests_links(query)
        structured = await self._generate_with_llm(
            prompt,
            chunks,
            allow_markdown_links=allow_links,
            response_style=response_style,
        )
        answer_text = self._finalize_answer_text(
            str(structured.get("answer", "")),
            allow_links=allow_links,
            chunks=chunks,
        )
        source_chunk_ids = self._resolve_source_chunk_ids(
            structured.get("source_chunks"),
            chunks,
        )
        grounding_metadata = self._infer_grounding_metadata(
            answer_text,
            chunks,
            source_chunk_ids,
        ) if chunks else self._infer_conversation_grounding_metadata(answer_text)

        result = GenerationResult(
            text=answer_text,
            citations=source_chunk_ids,
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
                **grounding_metadata,
                "confidence": structured.get("confidence"),
                "missing_information": structured.get("missing_information"),
                "citations": self._build_citations(
                    chunks,
                    source_chunk_ids,
                    include_links=allow_links,
                ),
            },
        )
        self._record_generation_response(result.text)
        self._record_generation_step_detail(
            context,
            query=query,
            system_prompt=self._build_system_prompt(
                allow_markdown_links=allow_links,
                response_style=response_style,
            ),
            prompt=prompt,
            context_block=context_block,
            chunks=chunks,
            result=result,
        )
        return result

    def _build_prompt(self, query: str, context_block: str, conversation_block: str) -> str:
        """Build a structured grounded RAG prompt."""
        link_instruction = (
            "When the user asks for a link or URL, include the relevant markdown links from the context in your answer."
            if query_requests_links(query)
            else "Do not include URLs or links in your answer unless the user explicitly asked for them."
        )
        return f"""You are a grounded RAG assistant.

Use only the provided sources below to answer the question.
Use conversation history when the user asks about earlier turns or the chat itself.
Return the answer in a structured format with these fields:
{", ".join(self.output_fields)}
If the available sources are insufficient, say so in the structured output.
Do not invent facts or use outside knowledge.
{link_instruction}
{_ANSWER_SCOPE_INSTRUCTION}
{_SYMBOL_PRESERVATION_INSTRUCTION}

Retrieved document context:
{context_block}

Conversation history:
{conversation_block or "(none)"}

Question:
{query}

Structured Answer:"""

    def _build_system_prompt(
        self,
        *,
        allow_markdown_links: bool,
        response_style: str,
    ) -> str:
        """The JSON-schema system message. See the base strategy for the rationale."""
        link_rule = (
            "The answer field may include markdown links when the user asked for links."
            if allow_markdown_links
            else "The answer field must be plain text only (no **, *, #, code fences, or URLs)."
        )
        return (
            "You are a grounded RAG assistant. "
            "Return ONLY valid JSON. "
            "Use the schema: "
            '{"answer": string, "confidence": "low"|"medium"|"high", '
            '"missing_information": boolean, "source_chunks": array of chunk_id UUID strings}. '
            "Put the full natural-language answer in answer. "
            "source_chunks must list only chunk_id UUIDs from the context, not excerpts. "
            "Do not wrap the JSON in markdown. "
            f"{link_rule} "
            f"{self._response_style_instruction(response_style)}"
        )

    async def _generate_with_llm(
        self,
        prompt: str,
        chunks: List[Chunk],
        *,
        allow_markdown_links: bool = False,
        response_style: str = "concise",
    ) -> dict[str, Any]:
        """Generate a JSON structured response with Ollama."""
        system_prompt = self._build_system_prompt(
            allow_markdown_links=allow_markdown_links,
            response_style=response_style,
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt, chunks=chunks)
        if not response.strip():
            return {
                "answer": "I do not have enough grounded evidence in the retrieved context to answer that.",
                "confidence": "low",
                "missing_information": True,
                "source_chunks": [chunk.id for chunk in chunks[:5]],
            }
        try:
            parsed = self._extract_json(response)
        except Exception:
            return {
                "answer": self._finalize_answer_text(
                    response,
                    allow_links=allow_markdown_links,
                    chunks=chunks,
                ),
                "confidence": "low" if not chunks else "medium",
                "missing_information": not bool(chunks),
                "source_chunks": [chunk.id for chunk in chunks[:5]],
            }

        parsed.setdefault("source_chunks", [chunk.id for chunk in chunks[:5]])
        parsed.setdefault("missing_information", not bool(chunks))
        parsed.setdefault("confidence", "low" if not chunks else "medium")
        parsed.setdefault(
            "answer",
            "I do not have enough grounded evidence in the retrieved context to answer that.",
        )
        parsed["answer"] = self._finalize_answer_text(
            str(parsed.get("answer", "")),
            allow_links=allow_markdown_links,
            chunks=chunks,
        )
        return parsed


class CitationGeneration(GenerationStrategy):
    """
    Citation-focused generation strategy.

    Suitable for:
    - High-grounding use cases
    - Evidence-backed answers
    - Responses that must include source citations
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize citation generation."""
        super().__init__(name="citation", config=config)
        self.model = str(config.get("model", os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud")))
        self.temperature = config.get("temperature", 0.1)
        self.max_context_chars = config.get("max_context_chars", 12000)

    async def execute(
        self,
        input_data: dict[str, Any],
        context: ExecutionContext,
    ) -> GenerationResult:
        """Generate a response with citations."""
        query = self._validate_query(input_data)
        raw_context = input_data.get("context", [])
        conversation_history = self._normalize_conversation_history(
            input_data.get("conversation_history", [])
        )
        response_style = self._normalize_response_style(input_data.get("response_style"))

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        source_chunk_ids = [chunk.id for chunk in chunks[:5]]

        conversation_block = self._build_conversation_block(conversation_history)
        if not chunks and not conversation_block:
            result = self._build_no_context_result(
                text="I don't have enough grounded evidence in the retrieved context to answer that.",
                model=self.model,
                temperature=self.temperature,
            )
            self._record_generation_response(result.text)
            return result

        context_block = self._build_context_block(
            chunks,
            self.max_context_chars,
            include_source=True,
        )
        prompt = self._build_prompt(query, context_block, conversation_block)
        allow_links = query_requests_links(query)
        answer = self._finalize_answer_text(
            await self._generate_with_llm(
                prompt,
                chunks,
                allow_markdown_links=allow_links,
                response_style=response_style,
            ),
            allow_links=allow_links,
            chunks=chunks,
        )

        result = GenerationResult(
            text=answer,
            citations=source_chunk_ids,
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
                **(
                    self._infer_grounding_metadata(answer, chunks, source_chunk_ids)
                    if chunks
                    else self._infer_conversation_grounding_metadata(answer)
                ),
                "citations": self._build_citations(
                    chunks,
                    source_chunk_ids,
                    include_links=allow_links,
                ),
            },
        )
        self._record_generation_response(result.text)
        self._record_generation_step_detail(
            context,
            query=query,
            system_prompt=self._build_system_prompt(
                allow_markdown_links=allow_links,
                response_style=response_style,
            ),
            prompt=prompt,
            context_block=context_block,
            chunks=chunks,
            result=result,
        )
        return result

    def _build_prompt(self, query: str, context_block: str, conversation_block: str) -> str:
        """Build a citation-focused grounded RAG prompt."""
        link_instruction = (
            "When the user asks for a link or URL, include the relevant markdown links from the context in your answer."
            if query_requests_links(query)
            else "Do not include URLs or links in your answer unless the user explicitly asked for them."
        )
        return f"""You are a grounded RAG assistant.

Use only the provided sources below to answer the question.
Every factual claim must be supported by either the retrieved document context or the conversation history.
Use conversation history when the user asks about earlier turns or the chat itself.
If the available sources do not contain enough information, say so clearly.
Do not invent facts or use outside knowledge.
{link_instruction}
{_ANSWER_SCOPE_INSTRUCTION}
When answering, cite supporting chunk ids in brackets.
{_SYMBOL_PRESERVATION_INSTRUCTION}
When answering from retrieved document context, cite supporting chunk ids in brackets.
If answering only from conversation history, do not invent chunk citations.

Retrieved document context:
{context_block}

Conversation history:
{conversation_block or "(none)"}

Question:
{query}

Answer:"""

    def _extract_citations(self, chunks: List[Chunk]) -> List[str]:
        """Extract citation labels from normalized chunks."""
        citations: List[str] = []

        for chunk in chunks:
            source = chunk.metadata.get("source")
            citation = source or chunk.id
            if citation not in citations:
                citations.append(citation)

        return citations

    def _build_system_prompt(
        self,
        *,
        allow_markdown_links: bool,
        response_style: str,
    ) -> str:
        """The citation system message. See the base strategy for the rationale."""
        formatting_rule = (
            "You may include markdown links in the form [label](url) when the user asked for links."
            if allow_markdown_links
            else "Respond in plain text only. Do not use markdown formatting (no **, *, #, or code fences)."
        )
        return (
            "You are a grounded RAG assistant. "
            "Answer using only the provided context and include bracketed chunk ids when relevant. "
            f"{formatting_rule} "
            f"{self._response_style_instruction(response_style)}"
        )

    async def _generate_with_llm(
        self,
        prompt: str,
        chunks: List[Chunk],
        *,
        allow_markdown_links: bool = False,
        response_style: str = "concise",
    ) -> str:
        """Generate a citation-focused answer with Ollama."""
        system_prompt = self._build_system_prompt(
            allow_markdown_links=allow_markdown_links,
            response_style=response_style,
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt, chunks=chunks)
        return self._finalize_answer_text(
            response,
            allow_links=allow_markdown_links,
            chunks=chunks,
        ) or (
            "I don't have enough grounded evidence in the retrieved context to answer that."
        )
