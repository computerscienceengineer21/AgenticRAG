"""Generation strategy implementations."""

from abc import ABC, abstractmethod
import json
import os
import re
from typing import Any, Dict, List

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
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

    async def _ollama_chat(self, prompt: str, system_prompt: str | None = None) -> str:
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
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("message") or {}
        return str(message.get("content") or "")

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
        if not chunks:
            return self._build_no_context_result(
                text="I don't have enough information in the retrieved context to answer that.",
                model=self.model,
                temperature=self.temperature,
            )

        context_block = self._build_context_block(chunks, self.max_context_chars)
        prompt = self._build_prompt(query, context_block)
        answer = await self._generate_with_llm(prompt)

        return GenerationResult(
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

    async def _generate_with_llm(self, prompt: str) -> str:
        """Generate a grounded natural-language response with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Answer only from the provided context. "
            "If the context is insufficient, say so explicitly."
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt)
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
        context_block = self._build_context_block(chunks, self.max_context_chars)
        prompt = self._build_prompt(query, context_block)
        structured_payload = await self._generate_with_llm(prompt, chunks)

        return GenerationResult(
            text=structured_payload,
            citations=[],
            metadata={
                "strategy": self.name,
                "model": self.model,
                "temperature": self.temperature,
                "grounded": True,
                "num_chunks": len(chunks),
                "output_fields": self.output_fields,
            },
        )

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

    async def _generate_with_llm(self, prompt: str, chunks: List[Chunk]) -> str:
        """Generate a JSON structured response with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Return ONLY valid JSON. "
            "Use the schema: "
            '{"answer": string, "confidence": "low"|"medium"|"high", '
            '"missing_information": boolean, "source_chunks": array, "prompt_length": number}. '
            "Do not wrap the JSON in markdown."
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt)
        if not response.strip():
            sources = [chunk.id for chunk in chunks[:3]]
            return json.dumps(
                {
                    "answer": "I do not have enough grounded evidence in the retrieved context to answer that.",
                    "confidence": "low",
                    "missing_information": True,
                    "source_chunks": sources,
                    "prompt_length": len(prompt),
                }
            )
        try:
            parsed = self._extract_json(response)
        except Exception:
            sources = [chunk.id for chunk in chunks[:3]]
            return json.dumps(
                {
                    "answer": response.strip(),
                    "confidence": "low" if not chunks else "medium",
                    "missing_information": not bool(chunks),
                    "source_chunks": sources,
                    "prompt_length": len(prompt),
                }
            )

        parsed.setdefault("source_chunks", [chunk.id for chunk in chunks[:3]])
        parsed.setdefault("prompt_length", len(prompt))
        parsed.setdefault("missing_information", not bool(chunks))
        parsed.setdefault("confidence", "low" if not chunks else "medium")
        parsed.setdefault(
            "answer",
            "I do not have enough grounded evidence in the retrieved context to answer that.",
        )
        return json.dumps(parsed)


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
        citations = self._extract_citations(chunks)

        if not chunks:
            return self._build_no_context_result(
                text="I don't have enough grounded evidence in the retrieved context to answer that.",
                model=self.model,
                temperature=self.temperature,
            )

        context_block = self._build_context_block(
            chunks,
            self.max_context_chars,
            include_source=True,
        )
        prompt = self._build_prompt(query, context_block)
        answer = await self._generate_with_llm(prompt, citations)

        return GenerationResult(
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

    async def _generate_with_llm(self, prompt: str, citations: List[str]) -> str:
        """Generate a citation-focused answer with Ollama."""
        system_prompt = (
            "You are a grounded RAG assistant. "
            "Answer using only the provided context and include bracketed chunk ids when relevant."
        )
        response = await self._ollama_chat(prompt, system_prompt=system_prompt)
        return response.strip() or "I don't have enough grounded evidence in the retrieved context to answer that."
