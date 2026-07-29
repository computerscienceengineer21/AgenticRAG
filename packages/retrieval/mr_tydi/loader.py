"""Mr. TyDi loader via Hugging Face parquet (no gated access, no dataset scripts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set

from datasets import load_dataset

from packages.shared.types import Chunk, Query

# Parquet layout: castorini/mr-tydi{,-corpus} @ refs/convert/parquet
_PARQUET_REVISION = "refs/convert/parquet"

MR_TYDI_LANGUAGES = (
    "arabic",
    "bengali",
    "english",
    "finnish",
    "indonesian",
    "japanese",
    "korean",
    "russian",
    "swahili",
    "telugu",
    "thai",
)

CorpusMode = Literal["gold", "limit", "train_passages"]


def _format_doc(title: str, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return title or text


def load_mr_tydi_queries(
    language: str = "english",
    split: str = "dev",
    *,
    limit: Optional[int] = None,
) -> List[dict]:
    """Load queries + relevance docids from ``castorini/mr-tydi`` parquet."""
    if language not in MR_TYDI_LANGUAGES:
        raise ValueError(f"Unknown language {language!r}. Choose from: {MR_TYDI_LANGUAGES}")

    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")

    ds = load_dataset(
        "castorini/mr-tydi",
        data_files={split: f"{language}/{split}/*.parquet"},
        split=split,
        revision=_PARQUET_REVISION,
    )
    rows = [dict(row) for row in ds]
    if limit is not None:
        rows = rows[:limit]
    return rows


def list_corpus_parquet_paths(language: str) -> List[str]:
    """List corpus parquet files (layout differs: english uses partial-train/, bengali uses train/)."""
    from huggingface_hub import HfApi

    api = HfApi()
    for subdir in ("partial-train", "train"):
        try:
            entries = list(
                api.list_repo_tree(
                    "castorini/mr-tydi-corpus",
                    repo_type="dataset",
                    revision=_PARQUET_REVISION,
                    path_in_repo=f"{language}/{subdir}",
                )
            )
        except Exception:
            continue
        paths = sorted(
            e.path
            for e in entries
            if getattr(e, "path", "").endswith(".parquet")
        )
        if paths:
            return paths
    raise ValueError(
        f"No corpus parquet found for language={language!r} on {_PARQUET_REVISION}"
    )


def _iter_corpus_parquet(parquet_path: str):
    ds = load_dataset(
        "castorini/mr-tydi-corpus",
        data_files={"train": parquet_path},
        split="train",
        revision=_PARQUET_REVISION,
        streaming=True,
    )
    yield from ds


def load_mr_tydi_corpus_docs(
    language: str,
    *,
    doc_ids: Optional[Set[str]] = None,
    max_docs: int = 5_000,
    max_shards: int = 3,
    mode: CorpusMode = "limit",
) -> Dict[str, dict]:
    """
    Load corpus passages from ``castorini/mr-tydi-corpus`` parquet.

    - ``limit``: index up to ``max_docs`` from the first shard(s).
    - ``gold``: stream shards until all ``doc_ids`` are found (for dev/test eval).
    """
    if language not in MR_TYDI_LANGUAGES:
        raise ValueError(f"Unknown language {language!r}. Choose from: {MR_TYDI_LANGUAGES}")

    found: Dict[str, dict] = {}
    targets = set(doc_ids) if doc_ids else None
    parquet_paths = list_corpus_parquet_paths(language)[:max_shards]

    for parquet_path in parquet_paths:
        for row in _iter_corpus_parquet(parquet_path):
            docid = str(row["docid"])
            if targets is not None:
                if docid not in targets or docid in found:
                    continue
            elif docid in found:
                continue
            elif len(found) >= max_docs:
                return found

            found[docid] = dict(row)

            if targets is not None and len(found) >= len(targets):
                return found

        if targets is not None and len(found) >= len(targets):
            break

    return found


def corpus_from_train_passages(query_rows: List[dict]) -> Dict[str, dict]:
    """Build docid -> row from positive passages in the train split (text included in queries file)."""
    docs: Dict[str, dict] = {}
    for row in query_rows:
        for passage in row.get("positive_passages") or []:
            docid = str(passage.get("docid", ""))
            if not docid or docid in docs:
                continue
            docs[docid] = {
                "docid": docid,
                "title": passage.get("title", ""),
                "text": passage.get("text", ""),
            }
    return docs


@dataclass
class MrTydiRetrievalBenchmark:
    """
    Mr. TyDi retrieval benchmark: corpus + queries + qrels-style gold doc ids.

    Uses open parquet exports (not gated).     Recommended modes:

    - ``split='train'``, ``corpus_mode='train_passages'`` — fast, no huge corpus download.
    - ``split='dev'``, ``corpus_mode='gold'`` — standard eval (scans corpus shards; can be slow).
    - ``corpus_mode='limit'`` — index first N docs only (pipeline smoke test).
    """

    language: str = "english"
    split: str = "dev"
    query_limit: Optional[int] = 50
    corpus_mode: CorpusMode = "gold"
    corpus_limit: int = 5_000
    max_corpus_shards: int = 5
    corpus_id: str = "mr-tydi"
    chunks: List[Chunk] = field(default_factory=list)
    queries: List[Query] = field(default_factory=list)
    gold_doc_ids: Dict[str, Set[str]] = field(default_factory=dict)

    def load(self) -> "MrTydiRetrievalBenchmark":
        query_rows = load_mr_tydi_queries(
            self.language,
            self.split,
            limit=self.query_limit,
        )

        self.queries = []
        self.gold_doc_ids = {}
        all_gold: Set[str] = set()

        for row in query_rows:
            qid = str(row["query_id"])
            positives = row.get("positive_passages") or []
            gold_ids = {str(p["docid"]) for p in positives if p.get("docid")}
            all_gold.update(gold_ids)

            self.gold_doc_ids[qid] = gold_ids
            self.queries.append(
                Query(
                    id=qid,
                    text=str(row["query"]).strip(),
                    metadata={
                        "corpus_id": self.corpus_id,
                        "language": self.language,
                        "split": self.split,
                        "num_relevant": len(gold_ids),
                        "query_type": "fact",
                        "document_type": "unstructured",
                        "metadata_filters": {
                            "corpus_id": self.corpus_id,
                        },
                    },
                )
            )

        if self.corpus_mode == "train_passages":
            if self.split != "train":
                raise ValueError("corpus_mode='train_passages' requires split='train'")
            docs = corpus_from_train_passages(query_rows)
        elif self.corpus_mode == "gold":
            docs = load_mr_tydi_corpus_docs(
                self.language,
                doc_ids=all_gold,
                max_shards=self.max_corpus_shards,
                mode="gold",
            )
        else:
            docs = load_mr_tydi_corpus_docs(
                self.language,
                max_docs=self.corpus_limit,
                max_shards=self.max_corpus_shards,
                mode="limit",
            )

        self.chunks = []
        for docid, row in docs.items():
            content = _format_doc(str(row.get("title", "")), str(row.get("text", "")))
            self.chunks.append(
                Chunk(
                    id=docid,
                    content=content,
                    document_id=docid,
                    chunk_index=0,
                    metadata={
                        "corpus_id": self.corpus_id,
                        "language": self.language,
                    },
                )
            )

        return self

    def gold_coverage(self) -> float:
        """Fraction of queries whose gold docids are all present in the indexed corpus."""
        if not self.queries:
            return 0.0
        indexed = {c.id for c in self.chunks}
        hit = 0
        for q in self.queries:
            gold = self.gold_doc_ids.get(q.id, set())
            if gold and gold.issubset(indexed):
                hit += 1
        return hit / len(self.queries)
