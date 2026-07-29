from __future__ import annotations

from pathlib import Path

import yaml

from packages.retrieval.model_prewarm import build_prewarm_plan, prewarm_models


def test_build_prewarm_plan_uses_policy_models(tmp_path: Path) -> None:
    policy_path = tmp_path / "query_policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "default_profile": {},
                "query_type_profiles": {},
                "adjustments": [],
                "policy": {
                    "reranker_models": {
                        "default": "bge-reranker-base",
                        "large": "bge-reranker-large",
                        "code": "code_aware",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    plan = build_prewarm_plan(
        embedding_model="BAAI/bge-m3",
        policy_path=str(policy_path),
    )

    assert plan["embedding_models"] == ["BAAI/bge-m3"]
    assert plan["reranker_models"] == [
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "bge-reranker-base",
        "bge-reranker-large",
        "code_aware",
    ]


def test_prewarm_models_calls_embedding_and_reranker_loaders(monkeypatch, tmp_path: Path) -> None:
    policy_path = tmp_path / "query_policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "default_profile": {},
                "query_type_profiles": {},
                "adjustments": [],
                "policy": {
                    "reranker_models": {
                        "default": "bge-reranker-base",
                        "large": "bge-reranker-large",
                        "code": "code_aware",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    embedding_calls: list[str] = []
    reranker_calls: list[str] = []

    monkeypatch.setattr(
        "packages.retrieval.model_prewarm.get_or_load_embedding_model",
        lambda model_name: embedding_calls.append(model_name),
    )
    monkeypatch.setattr(
        "packages.retrieval.model_prewarm.prewarm_reranker_model",
        lambda model_name: reranker_calls.append(model_name) or "stubbed",
    )

    summary = prewarm_models(
        embedding_model="BAAI/bge-m3",
        policy_path=str(policy_path),
    )

    assert embedding_calls == ["BAAI/bge-m3"]
    assert reranker_calls == [
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "bge-reranker-base",
        "bge-reranker-large",
        "code_aware",
    ]
    assert summary["failed"] == []
    assert len(summary["warmed"]) == 5
