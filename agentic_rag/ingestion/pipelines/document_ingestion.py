"""Independent document ingestion pipeline entrypoint."""

from packages.ingestion.pipeline import (
    IngestionConfig,
    IngestionPipeline,
    IngestionResult,
)


class DocumentIngestionPipeline(IngestionPipeline):
    """Thin facade preserving ingestion behavior from the existing pipeline."""
