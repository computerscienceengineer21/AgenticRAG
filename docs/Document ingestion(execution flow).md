
%% Document ingestion — execution flow (flowchart)

flowchart TB
    subgraph Entry["API entry points"]
        E1["POST /api/v1/ingest<br/>IngestionRequest.documents"]
        E2["POST /api/v1/ingest/upload<br/>List[UploadFile]"]
    end

    subgraph Prep["apps/api/routes/ingestion.py"]
        D1["documents from JSON"]
        D2["read file bytes → dicts<br/>(TODO: proper Document types)"]
    end

    subgraph Orch["Orchestration"]
        GO["GlobalOrchestrator.execute_ingestion()"]
        PLAN["PlannerAgent.build_ingestion_plan()"]
        EXEC["_execute_plan() — sequential deps"]
        WC["WorkflowContext"]
    end

    subgraph Pipeline["Ingestion agents"]
        P1["ParsingAgent<br/>strategy: auto"]
        P2["ChunkingAgent<br/>strategy: semantic, chunk_size=512"]
        P3["EmbeddingAgent<br/>strategy: openai"]
    end

    subgraph Strategies["StrategyRegistry"]
        SP["parsing: PyPDF, Unstructured, OCR, Tika"]
        SC["chunking: Fixed, Semantic, Hierarchical, Agentic"]
        SE["embedding: OpenAI, BGE, Qwen, Nomic"]
    end

    subgraph Storage["Persistence (target)"]
        VS[("VectorStore.insert()<br/>Chroma / Qdrant / FAISS / Milvus")]
    end

    E1 --> D1 --> GO
    E2 --> D2 --> GO
    GO --> WC --> PLAN --> EXEC

    EXEC --> P1 --> P2 --> P3
    P1 -.-> SP
    P2 -.-> SC
    P3 -.-> SE
    P3 --> VS

    GO --> IR["IngestionResponse<br/>ingestion_id, status=completed"]
    IR --> User(("User"))

    style P1 fill:#fce8e8
    style P2 fill:#fff4e6
    style P3 fill:#e8fce8
    style VS fill:#f0f0f0
