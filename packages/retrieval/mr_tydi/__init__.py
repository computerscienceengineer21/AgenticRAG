"""Mr. TyDi retrieval benchmark (open on Hugging Face parquet exports)."""

from packages.retrieval.mr_tydi.loader import (
    MR_TYDI_LANGUAGES,
    MrTydiRetrievalBenchmark,
    load_mr_tydi_queries,
)

__all__ = ["MrTydiRetrievalBenchmark", "load_mr_tydi_queries", "MR_TYDI_LANGUAGES"]
