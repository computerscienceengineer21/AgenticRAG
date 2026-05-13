classDiagram

%% =====================================================
%% CORE ORCHESTRATION
%% =====================================================

class GlobalOrchestrator {
    +executeQuery()
    +executeIngestion()
    +coordinateAgents()
    +manageWorkflow()
}

class PlannerAgent {
    +buildExecutionPlan()
    +selectPipeline()
    +optimizeExecution()
    +adaptiveRouting()
}

class DecisionEngine {
    +evaluateDecisionTree()
    +selectTool()
    +selectTechnique()
    +applyPolicies()
}

class ExecutionPlan {
    +steps
    +estimatedCost
    +estimatedLatency
    +executionMode
}

class WorkflowContext {
    +query
    +documents
    +metadata
    +userPreferences
    +executionHistory
}

class RuntimeStateStore {
    +saveState()
    +loadState()
    +checkpoint()
}

GlobalOrchestrator --> PlannerAgent
PlannerAgent --> DecisionEngine
PlannerAgent --> ExecutionPlan
GlobalOrchestrator --> WorkflowContext
GlobalOrchestrator --> RuntimeStateStore

%% =====================================================
%% BASE AGENT ABSTRACTION
%% =====================================================

class BaseAgent {
    <<abstract>>
    +execute()
    +validateInput()
    +selectTool()
    +emitMetrics()
}

class ToolRegistry {
    +registerTool()
    +getTool()
    +listTools()
}

class AgentCapability {
    +name
    +supportedTasks
    +constraints
}

BaseAgent --> ToolRegistry
BaseAgent --> AgentCapability

%% =====================================================
%% INGESTION MODULE
%% =====================================================

class ParsingAgent {
    +parse()
}

class ChunkingAgent {
    +chunk()
}

class EmbeddingAgent {
    +embed()
}

class ParserStrategy {
    <<interface>>
    +parse()
}

class ChunkingStrategy {
    <<interface>>
    +chunk()
}

class EmbeddingStrategy {
    <<interface>>
    +embed()
}

class PyPDFParser
class UnstructuredParser
class OCRParser
class TikaParser

class FixedChunking
class SemanticChunking
class HierarchicalChunking
class AgenticChunking

class OpenAIEmbedding
class BGEEmbedding
class QwenEmbedding
class NomicEmbedding

BaseAgent <|-- ParsingAgent
BaseAgent <|-- ChunkingAgent
BaseAgent <|-- EmbeddingAgent

ParserStrategy <|.. PyPDFParser
ParserStrategy <|.. UnstructuredParser
ParserStrategy <|.. OCRParser
ParserStrategy <|.. TikaParser

ChunkingStrategy <|.. FixedChunking
ChunkingStrategy <|.. SemanticChunking
ChunkingStrategy <|.. HierarchicalChunking
ChunkingStrategy <|.. AgenticChunking

EmbeddingStrategy <|.. OpenAIEmbedding
EmbeddingStrategy <|.. BGEEmbedding
EmbeddingStrategy <|.. QwenEmbedding
EmbeddingStrategy <|.. NomicEmbedding

ParsingAgent --> ParserStrategy
ChunkingAgent --> ChunkingStrategy
EmbeddingAgent --> EmbeddingStrategy

%% =====================================================
%% RETRIEVAL MODULE
%% =====================================================

class RetrievalAgent {
    +retrieve()
}

class QueryTransformAgent {
    +rewriteQuery()
}

class ReRankingAgent {
    +rerank()
}

class RetrievalStrategy {
    <<interface>>
    +search()
}

class QueryTransformStrategy {
    <<interface>>
    +transform()
}

class ReRankingStrategy {
    <<interface>>
    +rerank()
}

class DenseRetrieval
class SparseRetrieval
class HybridRetrieval
class GraphRetrieval
class ColBERTRetrieval

class HyDETransform
class MultiQueryTransform
class StepBackTransform
class QueryDecomposition

class CrossEncoderReranker
class LLMReranker
class ColBERTReranker
class FlashRankReranker

BaseAgent <|-- RetrievalAgent
BaseAgent <|-- QueryTransformAgent
BaseAgent <|-- ReRankingAgent

RetrievalStrategy <|.. DenseRetrieval
RetrievalStrategy <|.. SparseRetrieval
RetrievalStrategy <|.. HybridRetrieval
RetrievalStrategy <|.. GraphRetrieval
RetrievalStrategy <|.. ColBERTRetrieval

QueryTransformStrategy <|.. HyDETransform
QueryTransformStrategy <|.. MultiQueryTransform
QueryTransformStrategy <|.. StepBackTransform
QueryTransformStrategy <|.. QueryDecomposition

ReRankingStrategy <|.. CrossEncoderReranker
ReRankingStrategy <|.. LLMReranker
ReRankingStrategy <|.. ColBERTReranker
ReRankingStrategy <|.. FlashRankReranker

%% =====================================================
%% VECTOR DB LAYER
%% =====================================================

class VectorStore {
    <<interface>>
    +insert()
    +search()
    +filter()
}

class ChromaStore
class QdrantStore
class FAISSStore
class MilvusStore

VectorStore <|.. ChromaStore
VectorStore <|.. QdrantStore
VectorStore <|.. FAISSStore
VectorStore <|.. MilvusStore

RetrievalAgent --> VectorStore

%% =====================================================
%% GENERATION MODULE
%% =====================================================

class GenerationAgent {
    +generate()
}

class EvaluationAgent {
    +evaluate()
}

class GenerationStrategy {
    <<interface>>
    +generate()
}

class EvaluationStrategy {
    <<interface>>
    +evaluate()
}

class StandardGeneration
class StructuredGeneration
class CitationGeneration

class RAGASEvaluation
class HallucinationEvaluation
class HumanEvaluation

BaseAgent <|-- GenerationAgent
BaseAgent <|-- EvaluationAgent

GenerationStrategy <|.. StandardGeneration
GenerationStrategy <|.. StructuredGeneration
GenerationStrategy <|.. CitationGeneration

EvaluationStrategy <|.. RAGASEvaluation
EvaluationStrategy <|.. HallucinationEvaluation
EvaluationStrategy <|.. HumanEvaluation

%% =====================================================
%% LEARNING + FEEDBACK
%% =====================================================

class FeedbackManager {
    +collectFeedback()
    +scoreExecution()
}

class DecisionTreeTrainer {
    +retrainPolicies()
    +updateRoutingLogic()
}


FeedbackManager --> DecisionTreeTrainer
PlannerAgent --> FeedbackManager

%% =====================================================
%% OBSERVABILITY
%% =====================================================

class MetricsCollector {
    +recordLatency()
    +recordAccuracy()
}

class TraceManager {
    +traceExecution()
}

class PhoenixObserver {
    +logTrace()
}

MetricsCollector --> PhoenixObserver
TraceManager --> PhoenixObserver

GlobalOrchestrator --> MetricsCollector
GlobalOrchestrator --> TraceManager