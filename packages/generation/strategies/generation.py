"""Generation strategy implementations."""

from abc import ABC, abstractmethod
import json
import os
import re
import time
from typing import Any, Dict, List

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.observability.attributes import SpanAttributes
from packages.shared.types import Chunk, GenerationResult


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

    def _chunk_trace_payload(self, chunks: List[Chunk]) -> List[Dict[str, Any]]:
        """Build a compact chunk payload for Phoenix span attributes."""
        payload: List[Dict[str, Any]] = []
        for chunk in chunks:
            payload.append(
                {
                    "id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "source": chunk.metadata.get("source") or chunk.metadata.get("filename") or chunk.document_id,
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
            },
        )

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

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        if not chunks:
            result = self._build_no_context_result(
                text="I don't have enough information in the retrieved context to answer that.",
                model=self.model,
                temperature=self.temperature,
            )
            self._record_generation_response(result.text)
            return result

        context_block = self._build_context_block(chunks, self.max_context_chars)
        prompt = self._build_prompt(query, context_block)
        answer = await self._generate_with_llm(prompt, chunks)
        result = GenerationResult(
            text=answer,
            citations=[],
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
            },
        )
        self._record_generation_response(result.text)
        return result

    def _build_prompt(self, query: str, context_block: str) -> str:
        """Build a grounded RAG prompt."""
        return f"""You are a grounded RAG assistant.

Use only the context below to answer the question.
If the context does not contain enough information, say so clearly.
Do not invent facts or use outside knowledge.

Context:
{context_block}

Question:
{query}

Answer:"""

    async def _generate_with_llm(self, prompt: str, chunks: List[Chunk]) -> str:
        """Generate a grounded natural-language response with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Answer only from the provided context. "
            "If the context is insufficient, say so explicitly."
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt, chunks=chunks)
        return response.strip() or "I do not have enough grounded evidence in the retrieved context to answer that."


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

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        context_block = self._build_context_block(chunks, self.max_context_chars)
        prompt = self._build_prompt(query, context_block)
        structured = await self._generate_with_llm(prompt, chunks)
        source_chunk_ids = self._resolve_source_chunk_ids(
            structured.get("source_chunks"),
            chunks,
        )

        result = GenerationResult(
            text=str(structured.get("answer", "")),
            citations=source_chunk_ids,
            metadata={
                "confidence": structured.get("confidence"),
                "missing_information": structured.get("missing_information"),
                "source_chunk_ids": source_chunk_ids,
            },
        )
        self._record_generation_response(result.text)
        return result

    def _build_prompt(self, query: str, context_block: str) -> str:
        """Build a structured grounded RAG prompt."""
        return f"""You are a grounded RAG assistant.

Use only the context below to answer the question.
Return the answer in a structured format with these fields:
{", ".join(self.output_fields)}
If the context is insufficient, say so in the structured output.
Do not invent facts or use outside knowledge.

Context:
{context_block}

Question:
{query}

Structured Answer:"""

    async def _generate_with_llm(self, prompt: str, chunks: List[Chunk]) -> dict[str, Any]:
        """Generate a JSON structured response with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Return ONLY valid JSON. "
            "Use the schema: "
            '{"answer": string, "confidence": "low"|"medium"|"high", '
            '"missing_information": boolean, "source_chunks": array of chunk_id UUID strings}. '
            "Put the full natural-language answer in answer. "
            "source_chunks must list only chunk_id UUIDs from the context, not excerpts. "
            "Do not wrap the JSON in markdown."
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
                "answer": response.strip(),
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

        chunks = self._normalize_context(raw_context)
        self._record_generation_context(chunks)
        citations = self._extract_citations(chunks)

        if not chunks:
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
        prompt = self._build_prompt(query, context_block)
        answer = await self._generate_with_llm(prompt, chunks)

        result = GenerationResult(
            text=answer,
            citations=citations,
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
            },
        )
        self._record_generation_response(result.text)
        return result

    def _build_prompt(self, query: str, context_block: str) -> str:
        """Build a citation-focused grounded RAG prompt."""
        return f"""You are a grounded RAG assistant.

Use only the context below to answer the question.
Every factual claim must be supported by the provided context.
If the context does not contain enough information, say so clearly.
Do not invent facts or use outside knowledge.
When answering, cite supporting chunk ids in brackets.

Context:
{context_block}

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

    async def _generate_with_llm(self, prompt: str, chunks: List[Chunk]) -> str:
        """Generate a citation-focused answer with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Answer using only the provided context and include bracketed chunk ids when relevant."
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt, chunks=chunks)
        return response.strip() or "I don't have enough grounded evidence in the retrieved context to answer that."
