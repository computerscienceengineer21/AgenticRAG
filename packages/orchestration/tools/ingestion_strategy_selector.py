"""LLM-backed ingestion strategy selector tool.

Decisioning lives in the planner, but this tool provides an LLM-powered
suggestion for parser/chunker selection given candidate chains and signals.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import structlog

logger = structlog.get_logger(__name__)

# What each chunker actually does, so the model chooses on behaviour rather than on
# what the name sounds like. Keep in sync with
# packages/ingestion/strategies/chunking.py.
STRATEGY_DESCRIPTIONS = {
    "composite": (
        "Splits the document into typed regions (tables, code blocks, headed "
        "sections, prose) and chunks each on its own terms: tables stay whole with "
        "their header row, code blocks are never cut mid-statement, sections keep "
        "their heading. Best default for any document that mixes content types."
    ),
    "table_aware": (
        "Keeps tables intact and repeats the header row when one must be split; "
        "prose is sentence-split. Use for table-dominated documents."
    ),
    "html_aware": (
        "Splits on HTML/markdown heading sections, preserving heading paths and "
        "links. Use for web pages."
    ),
    "structure_aware": (
        "Splits on markdown headings only. Falls back to sentence splitting when the "
        "document has no heading structure."
    ),
    "hierarchical": (
        "Builds parent/child chunks at multiple sizes for multi-level retrieval; "
        "only the leaves are indexed. Use for long documents with deep structure."
    ),
    "semantic": (
        "Splits where the topic shifts, using embeddings. Highest quality for dense "
        "unstructured prose, but embeds the whole document at ingest, so it is slow "
        "and depends on the embedding service."
    ),
    "late_chunking": (
        "Sentence splitting at a larger size on section breaks. Use for long flowing "
        "prose where wider context matters more than precision."
    ),
    "fixed": (
        "Plain sentence splitting at a fixed size. The safe default when no "
        "structure is detectable."
    ),
}


class LLMSelectIngestionStrategiesTool:
    name = "llm_select_ingestion_strategies"

    def _ollama_chat(self, *, base_url: str, model: str, system: str, user: str) -> str:
        """
        Call an Ollama-compatible chat endpoint.

        Expects:
          POST {base_url}/api/chat
        """
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise ImportError("httpx is required for Ollama planner calls. Install with: pip install httpx") from exc

        url = base_url.rstrip("/") + "/api/chat"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }

        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()

        # Ollama returns: {"message":{"role":"assistant","content":"..."}, ...}
        msg = data.get("message") or {}
        return str(msg.get("content") or "{}")

    def run(
        self,
        *,
        document_path: str,
        document_category: str,
        signals: Dict[str, Any],
        parser_candidates: List[str],
        chunker_candidates: List[str],
        model: str | None = None,
    ) -> Dict[str, Any]:
        """Return a JSON decision with selected strategies and reasoning."""
        provider = os.environ.get("INGESTION_PLANNER_LLM_PROVIDER", "ollama").lower()
        model = model or os.environ.get("INGESTION_PLANNER_MODEL", "gemma4")

        system = (
            "You are an ingestion planner. Choose parsing and chunking strategies strictly from the provided candidates. "
            "Return ONLY valid JSON with keys: document_type, parser_strategy, chunking_strategy, fallbacks, reasoning."
        )

        user = {
            "document_path": document_path,
            "document_category": document_category,
            "signals": signals,
            "parser_candidates": parser_candidates,
            "chunker_candidates": chunker_candidates,
            # Without these the model was choosing between bare names like
            # "late_chunking" with nothing to tell it what any of them do.
            "chunker_descriptions": {
                name: STRATEGY_DESCRIPTIONS[name]
                for name in chunker_candidates
                if name in STRATEGY_DESCRIPTIONS
            },
            "constraints": {
                "parser_strategy_must_be_one_of": parser_candidates,
                "chunking_strategy_must_be_one_of": chunker_candidates,
                "fallbacks_must_be_subset_of": parser_candidates,
            },
        }

        try:
            if provider == "ollama":
                base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
                content = self._ollama_chat(
                    base_url=base_url,
                    model=model,
                    system=system,
                    user=json.dumps(user),
                )
            elif provider == "openai":
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise RuntimeError("OPENAI_API_KEY is not set; cannot use OpenAI strategy selector")
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=api_key)
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(user)},
                    ],
                    temperature=0.2,
                )
                content = resp.choices[0].message.content or "{}"
            else:
                raise RuntimeError(f"Unsupported planner LLM provider: {provider}")
        except Exception as exc:
            logger.error("llm_strategy_selector_failed", error=str(exc))
            raise

        try:
            decision = json.loads(content)
        except Exception as exc:
            raise RuntimeError(f"LLM returned non-JSON output: {content[:200]}") from exc

        return decision
