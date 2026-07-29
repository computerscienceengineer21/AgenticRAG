"""Model-backed reranking strategies for orchestrated query execution."""

from __future__ import annotations

import asyncio
from collections import Counter
from math import sqrt
import os
from typing import Any, Dict, List, Sequence, Tuple

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import Chunk, RetrievalResult

_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_CASCADE_STAGE_ONE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_BEDROCK_DEFAULT_MODEL = "bedrock_default"
_BEDROCK_MODEL_PREFIX = "bedrock:"


def get_or_load_cross_encoder(model_name: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for cross-encoder reranking"
        ) from exc

    cache_key = ("cross_encoder", model_name)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = CrossEncoder(model_name)
        _MODEL_CACHE[cache_key] = model
    return model


def get_or_load_flag_reranker(model_name: str) -> Any:
    try:
        from FlagEmbedding import FlagReranker  # type: ignore
    except ImportError as exc:
        raise ImportError("FlagEmbedding is required for BGE reranker models") from exc

    cache_key = ("flag_reranker", model_name)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = FlagReranker(model_name, use_fp16=False)
        _MODEL_CACHE[cache_key] = model
    return model


def is_bedrock_model(model_name: str) -> bool:
    normalized = model_name.strip()
    return normalized == _BEDROCK_DEFAULT_MODEL or normalized.startswith(_BEDROCK_MODEL_PREFIX) or normalized.startswith("arn:aws")


def _resolve_bedrock_model_arn(model_name: str) -> str:
    normalized = model_name.strip()
    if normalized == _BEDROCK_DEFAULT_MODEL:
        default_arn = os.getenv("BEDROCK_RERANK_MODEL_ARN", "").strip()
        if not default_arn:
            raise ValueError(
                "BEDROCK_RERANK_MODEL_ARN must be set when using reranker model 'bedrock_default'"
            )
        return default_arn
    if normalized.startswith(_BEDROCK_MODEL_PREFIX):
        return normalized[len(_BEDROCK_MODEL_PREFIX) :].strip()
    return normalized


def _resolve_bedrock_region(model_arn: str, explicit_region: str | None = None) -> str | None:
    if explicit_region:
        return explicit_region
    arn_parts = model_arn.split(":")
    if len(arn_parts) > 3 and arn_parts[0] == "arn":
        return arn_parts[3] or None
    return (
        os.getenv("BEDROCK_REGION")
        or os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or None
    )


def get_or_load_bedrock_client(region_name: str | None = None) -> Any:
    try:
        import boto3  # type: ignore
    except ImportError as exc:
        raise ImportError("boto3 is required for Amazon Bedrock reranking") from exc

    cache_key = ("bedrock_client", region_name or "")
    client = _MODEL_CACHE.get(cache_key)
    if client is None:
        client_kwargs = {"service_name": "bedrock-agent-runtime"}
        if region_name:
            client_kwargs["region_name"] = region_name
        client = boto3.client(**client_kwargs)
        _MODEL_CACHE[cache_key] = client
    return client


def prewarm_reranker_model(model_name: str) -> str:
    normalized_model = model_name.lower()
    if is_bedrock_model(model_name):
        model_arn = _resolve_bedrock_model_arn(model_name)
        get_or_load_bedrock_client(_resolve_bedrock_region(model_arn))
        return "bedrock"
    if normalized_model in {"bge-reranker-base", "bge-reranker-large", "bge-reranker-v2-m3"}:
        get_or_load_flag_reranker(model_name)
        return "flag_reranker"
    if normalized_model == "code_aware":
        get_or_load_cross_encoder(_CASCADE_STAGE_ONE_MODEL)
        return "cross_encoder"
    get_or_load_cross_encoder(model_name)
    return "cross_encoder"


class _BaseRerankingStrategy(Strategy[RetrievalResult, RetrievalResult]):
    """Shared reranking implementation with model-backed and lexical fallback paths."""

    def __init__(self, *, name: str, config: dict) -> None:
        super().__init__(name=name, config=config)
        self.candidate_k = int(config.get("candidate_k", 0) or 0)
        self.model_name = str(config.get("model", "") or "")
        self.bedrock_region = str(config.get("bedrock_region", "") or "").strip() or None
        self.bedrock_additional_model_request_fields = dict(
            config.get("bedrock_additional_model_request_fields", {}) or {}
        )

    async def execute(
        self,
        input_data: RetrievalResult,
        context: ExecutionContext,
    ) -> RetrievalResult:
        query_text = str((input_data.metadata or {}).get("query_text") or "").strip()
        ranked = list(zip(input_data.chunks, input_data.scores))
        if not ranked:
            return RetrievalResult(
                chunks=[],
                scores=[],
                metadata={
                    **dict(input_data.metadata or {}),
                    "reranked": True,
                    "reranker_strategy": self.name,
                    "reranker_model": self.model_name or "lexical-fallback",
                },
            )

        rerank_limit = self._resolve_candidate_k(len(ranked))
        candidates = ranked[:rerank_limit]
        remainder = ranked[rerank_limit:]

        if query_text:
            reranked_candidates, backend = await self._rerank_candidates(query_text, candidates)
        else:
            reranked_candidates, backend = self._lexical_rerank("", candidates)

        final_ranked = reranked_candidates + remainder
        return RetrievalResult(
            chunks=[chunk for chunk, _ in final_ranked],
            scores=[score for _, score in final_ranked],
            metadata={
                **dict(input_data.metadata or {}),
                "reranked": True,
                "reranker_strategy": self.name,
                "reranker_model": self.model_name or backend,
                "reranker_backend": backend,
                "reranker_candidate_k": rerank_limit,
            },
        )

    def _resolve_candidate_k(self, total: int) -> int:
        if self.candidate_k <= 0:
            return total
        return min(max(self.candidate_k, 1), total)

    async def _rerank_candidates(
        self,
        query_text: str,
        ranked: List[Tuple[Chunk, float]],
    ) -> Tuple[List[Tuple[Chunk, float]], str]:
        if self.model_name:
            try:
                scores = await asyncio.to_thread(
                    self._score_pairs_with_model,
                    query_text,
                    [chunk.content for chunk, _ in ranked],
                    self.model_name,
                )
                rescored = [
                    (chunk, float(score))
                    for (chunk, _original_score), score in zip(ranked, scores)
                ]
                rescored.sort(key=lambda item: item[1], reverse=True)
                return rescored, "model"
            except Exception:
                pass

        return self._lexical_rerank(query_text, ranked)

    def _score_pairs_with_model(
        self,
        query_text: str,
        documents: Sequence[str],
        model_name: str,
    ) -> List[float]:
        if is_bedrock_model(model_name):
            return self._score_with_bedrock(query_text, documents, model_name)
        normalized_model = model_name.lower()
        if normalized_model in {"bge-reranker-base", "bge-reranker-large", "bge-reranker-v2-m3"}:
            return self._score_with_flag_embedding(query_text, documents, model_name)
        if normalized_model == "code_aware":
            return self._score_with_cross_encoder(
                query_text,
                documents,
                _CASCADE_STAGE_ONE_MODEL,
            )
        return self._score_with_cross_encoder(query_text, documents, model_name)

    def _score_with_cross_encoder(
        self,
        query_text: str,
        documents: Sequence[str],
        model_name: str,
    ) -> List[float]:
        model = get_or_load_cross_encoder(model_name)
        pairs = [(query_text, document) for document in documents]
        scores = model.predict(pairs)
        return [float(score) for score in scores]

    def _score_with_flag_embedding(
        self,
        query_text: str,
        documents: Sequence[str],
        model_name: str,
    ) -> List[float]:
        model = get_or_load_flag_reranker(model_name)
        pairs = [[query_text, document] for document in documents]
        scores = model.compute_score(pairs)
        if isinstance(scores, (int, float)):
            return [float(scores)]
        return [float(score) for score in scores]

    def _score_with_bedrock(
        self,
        query_text: str,
        documents: Sequence[str],
        model_name: str,
    ) -> List[float]:
        model_arn = _resolve_bedrock_model_arn(model_name)
        client = get_or_load_bedrock_client(
            _resolve_bedrock_region(model_arn, explicit_region=self.bedrock_region)
        )
        response = client.rerank(
            queries=[
                {
                    "textQuery": {"text": query_text},
                    "type": "TEXT",
                }
            ],
            rerankingConfiguration={
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {
                        "modelArn": model_arn,
                        "additionalModelRequestFields": self.bedrock_additional_model_request_fields,
                    },
                    "numberOfResults": len(documents),
                },
                "type": "BEDROCK_RERANKING_MODEL",
            },
            sources=[
                {
                    "inlineDocumentSource": {
                        "textDocument": {"text": document},
                        "type": "TEXT",
                    },
                    "type": "INLINE",
                }
                for document in documents
            ],
        )
        scores = [0.0] * len(documents)
        for item in response.get("results", []):
            index = int(item.get("index", -1))
            if 0 <= index < len(scores):
                scores[index] = float(item.get("relevanceScore", 0.0))
        return scores

    def _lexical_rerank(
        self,
        query_text: str,
        ranked: List[Tuple[Chunk, float]],
    ) -> Tuple[List[Tuple[Chunk, float]], str]:
        query_tokens = self._tokenize(query_text)
        rescored: List[Tuple[Chunk, float]] = []
        for rank_index, (chunk, original_score) in enumerate(ranked):
            overlap_score = self._lexical_similarity(query_tokens, self._tokenize(chunk.content))
            adjusted = (0.7 * overlap_score) + (0.3 * float(original_score)) - (rank_index * 1e-6)
            rescored.append((chunk, adjusted))
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored, "lexical-fallback"

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [token for token in text.lower().split() if token]

    @staticmethod
    def _lexical_similarity(query_tokens: List[str], document_tokens: List[str]) -> float:
        if not query_tokens or not document_tokens:
            return 0.0
        query_counts = Counter(query_tokens)
        doc_counts = Counter(document_tokens)
        dot = sum(query_counts[token] * doc_counts.get(token, 0) for token in query_counts)
        query_norm = sqrt(sum(value * value for value in query_counts.values()))
        doc_norm = sqrt(sum(value * value for value in doc_counts.values()))
        if query_norm == 0.0 or doc_norm == 0.0:
            return 0.0
        return float(dot / (query_norm * doc_norm))


class SingleStageReranking(_BaseRerankingStrategy):
    """Single-stage reranker keyed by planner mode `single`."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="single", config=config)


class CascadingReranking(_BaseRerankingStrategy):
    """Two-stage reranker keyed by planner mode `cascading`."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="cascading", config=config)

    async def _rerank_candidates(
        self,
        query_text: str,
        ranked: List[Tuple[Chunk, float]],
    ) -> Tuple[List[Tuple[Chunk, float]], str]:
        first_stage = ranked[: min(len(ranked), 50)]
        remainder = ranked[len(first_stage) :]

        stage_one_strategy = SingleStageReranking(
            {
                **self.config,
                "model": _CASCADE_STAGE_ONE_MODEL,
                "candidate_k": len(first_stage),
            }
        )
        stage_one_ranked, backend = await stage_one_strategy._rerank_candidates(
            query_text,
            first_stage,
        )

        top_second_stage = stage_one_ranked[: min(len(stage_one_ranked), 20)]
        if self.model_name:
            stage_two_strategy = SingleStageReranking(
                {
                    **self.config,
                    "model": self.model_name,
                    "candidate_k": len(top_second_stage),
                }
            )
            top_second_stage, second_backend = await stage_two_strategy._rerank_candidates(
                query_text,
                top_second_stage,
            )
            backend = f"{backend}+{second_backend}"

        combined = top_second_stage + stage_one_ranked[len(top_second_stage) :] + remainder
        return combined, backend


class CrossEncoderReranking(_BaseRerankingStrategy):
    """Direct cross-encoder alias used by agent callers and tests."""

    def __init__(self, config: dict) -> None:
        merged = {"model": _CASCADE_STAGE_ONE_MODEL, **config}
        super().__init__(name="cross_encoder", config=merged)
