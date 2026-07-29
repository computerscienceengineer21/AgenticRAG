"""Load ai4bharat/MILU for retrieval benchmarking (gated HF dataset)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from packages.shared.types import Chunk, Document, Query


def _format_mcq_row(row: Dict[str, Any]) -> str:
    """Turn a MILU MCQ row into indexable passage text."""
    question = (
        row.get("question")
        or row.get("Question")
        or row.get("input")
        or row.get("prompt")
        or ""
    )
    parts = [str(question).strip()]

    choices = row.get("choices") or row.get("options")
    if isinstance(choices, dict):
        for key in sorted(choices.keys()):
            parts.append(f"{key}) {choices[key]}")
    elif isinstance(choices, list):
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, choice in enumerate(choices):
            label = labels[i] if i < len(labels) else str(i)
            parts.append(f"{label}) {choice}")
    else:
        for letter in "ABCDEF":
            if letter in row and row[letter] is not None:
                parts.append(f"{letter}) {row[letter]}")

    subject = row.get("subject") or row.get("Subject")
    domain = row.get("domain") or row.get("Domain")
    if subject:
        parts.append(f"Subject: {subject}")
    if domain:
        parts.append(f"Domain: {domain}")

    return "\n".join(p for p in parts if p)


def _extract_gold_answer(row: Dict[str, Any]) -> Optional[str]:
    for key in ("answer", "Answer", "correct", "label", "gold"):
        if key in row and row[key] is not None:
            return str(row[key])
    return None


def load_milu_from_json(
    path: Union[str, Path],
    *,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load MILU-style MCQ rows from a local JSON file (no Hugging Face token).

    Accepts a JSON list of objects or ``{"data": [...]}`` / ``{"questions": [...]}``.
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        for key in ("data", "questions", "rows", "examples"):
            if key in payload and isinstance(payload[key], list):
                rows = payload[key]
                break
        else:
            raise ValueError(f"Unsupported JSON shape in {path}")
    else:
        raise ValueError(f"Unsupported JSON root type in {path}")

    if limit is not None:
        rows = rows[:limit]
    return [dict(r) for r in rows]


class MiluDatasetAccessError(RuntimeError):
    """Raised when ai4bharat/MILU cannot be downloaded (gated / not authenticated)."""


_MILU_ACCESS_HELP = """
MILU (ai4bharat/MILU) is a gated Hugging Face dataset — anonymous download is not allowed.

Fix (pick one):

  A) Authenticate for full MILU
     1. Open https://huggingface.co/datasets/ai4bharat/MILU and click "Agree and access"
     2. huggingface-cli login
        OR:  export HF_TOKEN=hf_...
     3. Re-run without --local-sample

  B) Run without Hugging Face MILU (local sample)
     python scripts/run_milu_retrieval.py --local-sample --reindex
"""


def resolve_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    """HF token from CLI arg, env vars, or ``huggingface-cli login`` cache."""
    if explicit:
        return explicit
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(env_key)
        if value:
            return value
    try:
        from huggingface_hub import get_token

        return get_token()
    except ImportError:
        return None


def load_milu_split(
    language: str = "Hindi",
    split: str = "validation",
    *,
    limit: Optional[int] = None,
    token: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load MILU from Hugging Face (``ai4bharat/MILU``).

    Gated: accept terms on the Hub, then ``huggingface-cli login`` or set ``HF_TOKEN``.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("MILU loading requires: pip install datasets") from exc

    hf_token = resolve_hf_token(token)
    try:
        ds = load_dataset(
            "ai4bharat/MILU",
            data_dir=language,
            split=split,
            token=hf_token,
        )
    except Exception as exc:
        message = str(exc).lower()
        if "gated" in message or "authenticated" in message or "not found" in message:
            raise MiluDatasetAccessError(_MILU_ACCESS_HELP.strip()) from exc
        raise

    rows = [dict(row) for row in ds]
    if limit is not None:
        rows = rows[:limit]
    return rows


@dataclass
class MiluRetrievalBenchmark:
    """
    Build corpus + queries from MILU for retrieval-only evaluation.

    Each MCQ row is one chunk (passage = question + options + subject).
    Query text = question only; gold relevant chunk id = same row's chunk id.
  """

    language: str = "Hindi"
    split: str = "validation"
    limit: Optional[int] = 100
    token: Optional[str] = None
    data_path: Optional[Union[str, Path]] = None
    corpus_id: str = "milu"
    chunks: List[Chunk] = field(default_factory=list)
    queries: List[Query] = field(default_factory=list)
    gold_chunk_ids: Dict[str, str] = field(default_factory=dict)

    def load(self) -> "MiluRetrievalBenchmark":
        if self.data_path is not None:
            rows = load_milu_from_json(self.data_path, limit=self.limit)
        else:
            rows = load_milu_split(
                self.language,
                self.split,
                limit=self.limit,
                token=self.token,
            )
        self.chunks = []
        self.queries = []
        self.gold_chunk_ids = {}

        for idx, row in enumerate(rows):
            chunk_id = f"milu-{self.language}-{self.split}-{idx}"
            doc_id = chunk_id
            content = _format_mcq_row(row)
            question = (
                row.get("question")
                or row.get("Question")
                or row.get("input")
                or content.split("\n", 1)[0]
            )
            metadata = {
                "corpus_id": self.corpus_id,
                "language": self.language,
                "split": self.split,
                "subject": row.get("subject") or row.get("Subject"),
                "domain": row.get("domain") or row.get("Domain"),
                "gold_answer": _extract_gold_answer(row),
                "query_type": "fact",
                "document_type": "unstructured",
            }
            chunk = Chunk(
                id=chunk_id,
                content=content,
                document_id=doc_id,
                chunk_index=0,
                metadata={k: v for k, v in metadata.items() if v is not None},
            )
            self.chunks.append(chunk)
            query = Query(
                id=f"q-{chunk_id}",
                text=str(question).strip(),
                metadata={
                    **metadata,
                    "metadata_filters": {
                        "corpus_id": self.corpus_id,
                    },
                },
            )
            self.queries.append(query)
            self.gold_chunk_ids[query.id] = chunk_id

        return self

    def to_documents(self) -> List[Document]:
        return [
            Document(id=c.document_id, content=c.content, metadata=c.metadata)
            for c in self.chunks
        ]
