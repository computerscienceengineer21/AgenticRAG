"""Evaluation sub-package."""

from packages.observability.evaluation.dataset_generator import DatasetGenerator
from packages.observability.evaluation.evaluators import (
    AnswerRelevanceEvaluator,
    BaseEvaluator,
    FaithfulnessEvaluator,
    HallucinationEvaluator,
    QueryRewriteQualityEvaluator,
    RetrievalRelevanceEvaluator,
)
from packages.observability.evaluation.phoenix_exporter import PhoenixExporter
from packages.observability.evaluation.pipeline import EvaluationPipeline
from packages.observability.evaluation.ragas_evaluators import (
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    GroundednessEvaluator,
    MRREvaluator,
    NDCGEvaluator,
    PrecisionAtKEvaluator,
    RecallAtKEvaluator,
)
from packages.observability.evaluation.schemas import (
    EvaluationDataset,
    EvaluationReport,
    EvaluationResult,
    EvaluationSample,
)
from packages.observability.evaluation.synthetic_generator import SyntheticDatasetGenerator

__all__ = [
    # Schemas
    "EvaluationSample",
    "EvaluationDataset",
    "EvaluationResult",
    "EvaluationReport",
    # LLM-judge evaluators
    "BaseEvaluator",
    "RetrievalRelevanceEvaluator",
    "HallucinationEvaluator",
    "FaithfulnessEvaluator",
    "AnswerRelevanceEvaluator",
    "QueryRewriteQualityEvaluator",
    # Ranking metrics
    "RecallAtKEvaluator",
    "PrecisionAtKEvaluator",
    "MRREvaluator",
    "NDCGEvaluator",
    # Context quality (Ragas-backed)
    "ContextPrecisionEvaluator",
    "ContextRecallEvaluator",
    "GroundednessEvaluator",
    # Pipeline & datasets
    "EvaluationPipeline",
    "DatasetGenerator",
    "SyntheticDatasetGenerator",
    "PhoenixExporter",
]
