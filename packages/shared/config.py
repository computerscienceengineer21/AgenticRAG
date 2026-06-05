"""Configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Any, Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    allowed_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"]
    )

    model_config = SettingsConfigDict(env_prefix="API_")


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
