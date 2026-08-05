"""Configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Any, Dict, List, Optional
from typing_extensions import Annotated

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """Database configuration."""

    url: str = Field(default="postgresql+asyncpg://user:password@localhost:5432/agentic_rag")
    pool_size: int = Field(default=10)
    max_overflow: int = Field(default=20)
    echo: bool = Field(default=False)

    model_config = SettingsConfigDict(env_prefix="DATABASE_")


class RedisSettings(BaseSettings):
    """Redis configuration."""

    url: str = Field(default="redis://localhost:6379/0")
    max_connections: int = Field(default=50)

    model_config = SettingsConfigDict(env_prefix="REDIS_")


class VectorStoreSettings(BaseSettings):
    """Vector store configuration."""

    chroma_host: str = Field(default="localhost")
    chroma_port: int = Field(default=8001)
    qdrant_url: str = Field(default="http://localhost:6333")
    milvus_host: str = Field(default="localhost")
    milvus_port: int = Field(default=19530)

    model_config = SettingsConfigDict(env_prefix="")


class ElasticsearchSettings(BaseSettings):
    """Elasticsearch sparse (BM25) index configuration — loaded from .env only."""

    url: str = Field(default="http://localhost:9200")
    index_name: str = Field(default="chunks")
    request_timeout: int = Field(default=30)
    reset_index: bool = Field(
        default=False,
        description="If true, delete and recreate the index before bulk indexing",
    )

    model_config = SettingsConfigDict(env_prefix="ELASTICSEARCH_")


class LLMSettings(BaseSettings):
    """LLM provider configuration."""

    openai_api_key: Optional[str] = Field(default=None)
    anthropic_api_key: Optional[str] = Field(default=None)
    cohere_api_key: Optional[str] = Field(default=None)
    bedrock_region: Optional[str] = Field(default=None)
    bedrock_rerank_model_arn: Optional[str] = Field(default=None)
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    bge_model_name: str = Field(default="BAAI/bge-large-en-v1.5")

    model_config = SettingsConfigDict(env_prefix="")


class ObservabilitySettings(BaseSettings):
    """Observability configuration."""

    enable_tracing: bool = Field(default=True)
    enable_metrics: bool = Field(default=True)
    phoenix_collector_endpoint: str = Field(default="http://localhost:6006")
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")

    model_config = SettingsConfigDict(env_prefix="")


class DeepResearchSettings(BaseSettings):
    """Deep research escalation configuration.

    Applies when normal single-pass RAG fails to answer. ``max_depth`` is
    additionally clamped to ``packages.deep_research.schemas.HARD_DEPTH_CAP``,
    and ``max_total_hops`` bounds the whole run so the loop cannot spin
    indefinitely regardless of how deep it is allowed to reason.
    """

    enabled: bool = Field(default=True)
    max_depth: int = Field(default=3)
    max_total_hops: int = Field(default=12)
    breadth: int = Field(default=3)
    time_budget_s: float = Field(default=90.0)
    sub_question_top_k: int = Field(default=6)
    max_evidence_chunks: int = Field(default=40)
    stagnation_hops: int = Field(default=2)

    model_config = SettingsConfigDict(env_prefix="DEEP_RAG_")


class PlanningSettings(BaseSettings):
    """Grounded query planning: probe retrieval, plan execution, presentation.

    Off by default. With ``probe_enabled`` false the pipeline behaves exactly as it
    did before — the query transform stage plans from the query text alone — so each
    stage of this feature can be turned on independently and rolled back on its own.
    """

    # Stage 1: the wide, un-reranked pass whose results describe the corpus to the
    # planner. Deliberately larger than the answering top_k, because these chunks are
    # a hint about what exists, not the evidence the answer is built from.
    probe_enabled: bool = Field(default=False)
    probe_top_k: int = Field(default=40)
    digest_max_chars: int = Field(default=4000)

    # Stage 2: the single grounded planning call that replaces blind decomposition.
    # Requires the probe — planning without a digest is what the pipeline already does.
    planning_enabled: bool = Field(default=False)
    max_plan_steps: int = Field(default=6)

    # Stage 3: hop budgets per planned approach. `deep` reuses DeepResearchSettings.
    multi_step_max_hops: int = Field(default=2)
    table_first_max_hops: int = Field(default=2)

    # Stage 4: structured presentation blocks alongside the prose answer.
    presentation_enabled: bool = Field(default=False)
    max_presentation_blocks: int = Field(default=6)

    model_config = SettingsConfigDict(env_prefix="PLANNING_")


class TableSettings(BaseSettings):
    """Table extraction, chunking and query configuration.

    Covers the three stages a table passes through: recovering its structure at
    parse time, keeping it intact through chunking, and — for tables too large to
    answer from context — querying it with SQL.
    """

    # Extraction. Superscripts are read from PyMuPDF's span flag and always
    # honoured; subscripts have no flag and are inferred from size plus baseline,
    # so they are opt-out in case a corpus trips the heuristic.
    subscript_heuristic_enabled: bool = Field(default=True)
    pdfplumber_geometry_fallback: bool = Field(default=True)

    # Chunking. Tables are exempt from the prose chunk size so a small table is
    # never split; above this they split by row with the header repeated.
    chunk_max_chars: int = Field(default=4000)

    # Query engine.
    query_enabled: bool = Field(default=True)
    # Cells a table needs before it is stored as a queryable artifact. Set low
    # deliberately: at 200 an ordinary report table (a 10x4 financial summary is 40
    # cells) never qualified, so the arithmetic engine existed but never ran on the
    # documents it was built for. 24 admits those while still excluding the 2-3 cell
    # fragments that page-split detection produces.
    query_min_cells: int = Field(default=24)

    # Row-level indexing. Makes a direct lookup ("what does branch BR0042 charge?")
    # answerable by retrieval instead of by generating SQL. Capped because one row
    # per vector does not scale: a 50k-row sheet must not add 50k vectors.
    row_index_enabled: bool = Field(default=True)
    row_index_max_rows: int = Field(default=2000)
    # How many chunks from a single table may reach the generation context. The
    # context block fills a character budget in order and then stops, so an
    # uncapped table can evict every other piece of evidence.
    row_context_max_chunks: int = Field(default=5)
    artifact_dir: str = Field(default="./data/tables")
    sql_row_limit: int = Field(default=200)
    sql_timeout_s: float = Field(default=10.0)
    # How many retrieved tables may be queried for one question. A runaway guard,
    # not a working limit: every artifact-backed table among the retrieved chunks is
    # queried, because a question can span two and answering from whichever ranked
    # first silently drops the rest. Candidates run concurrently, and a table whose
    # columns cannot answer returns "unanswerable" for the cost of one call.
    query_max_tables: int = Field(default=8)
    # Rows rendered into the generation context across *all* answering tables. Result
    # chunks are prepended ahead of the retrieved passages, so without a shared
    # budget several wide result sets evict the prose the answer also needs.
    sql_total_row_limit: int = Field(default=50)

    model_config = SettingsConfigDict(env_prefix="TABLE_")


class PluginSettings(BaseSettings):
    """Plugin system configuration."""

    plugin_directory: str = Field(default="./packages/plugins")
    enable_plugin_auto_discovery: bool = Field(default=True)

    model_config = SettingsConfigDict(env_prefix="")


class APISettings(BaseSettings):
    """API configuration."""

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    workers: int = Field(default=4)
    reload: bool = Field(default=True)
    prewarm_models: bool = Field(default=True)
    allowed_origins: Annotated[List[str], NoDecode] = Field(
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        validation_alias=AliasChoices("API_ALLOWED_ORIGINS", "ALLOWED_ORIGINS"),
    )

    model_config = SettingsConfigDict(env_prefix="API_")

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _normalize_allowed_origins(cls, value: object) -> object:
        if isinstance(value, str):
            value = [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, list):
            expanded: List[str] = []
            for origin in value:
                if not isinstance(origin, str):
                    continue
                normalized = origin.strip()
                if not normalized:
                    continue
                expanded.append(normalized)
                if normalized.startswith("http://localhost:"):
                    expanded.append(normalized.replace("http://localhost:", "http://127.0.0.1:", 1))
                elif normalized.startswith("http://127.0.0.1:"):
                    expanded.append(normalized.replace("http://127.0.0.1:", "http://localhost:", 1))
            return list(dict.fromkeys(expanded))
        return value


class Settings(BaseSettings):
    """Main application settings."""

    app_env: str = Field(default="development")
    app_name: str = Field(default="agentic-rag")
    app_version: str = Field(default="0.1.0")
    log_level: str = Field(default="INFO")
    secret_key: str = Field(default="change-me-in-production")

    # Sub-settings
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    elasticsearch: ElasticsearchSettings = Field(default_factory=ElasticsearchSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    deep_research: DeepResearchSettings = Field(default_factory=DeepResearchSettings)
    planning: PlanningSettings = Field(default_factory=PlanningSettings)
    table: TableSettings = Field(default_factory=TableSettings)
    plugin: PluginSettings = Field(default_factory=PluginSettings)
    api: APISettings = Field(default_factory=APISettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance (single source of truth: project root ``.env``).

    Returns:
        Settings instance
    """
    from dotenv import load_dotenv

    load_dotenv()
    return Settings()
