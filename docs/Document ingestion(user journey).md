%% Document ingestion - user journey (sequence)

sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI
    participant Orch as GlobalOrchestrator
    participant Planner as PlannerAgent
    participant Parse as ParsingAgent
    participant Chunk as ChunkingAgent
    participant Embed as EmbeddingAgent
    participant VS as VectorStore
    participant Obs as Observability

    alt JSON ingest
        User->>API: POST /api/v1/ingest<br/>{documents: [...]}
        API->>API: ExecutionContext()
    else File upload
        User->>API: POST /api/v1/ingest/upload<br/>(multipart files)
        API->>API: Read bytes → {filename, content}<br/>(TODO: temp save / typed docs)
        API->>API: ExecutionContext()
    end

    API->>Orch: execute_ingestion(documents, context)
    Note over Orch,Obs: @trace_pipeline(name="ingestion_pipeline")

    Orch->>Orch: WorkflowContext()
    Orch->>Planner: build_ingestion_plan(documents, ...)
    Planner-->>Orch: ExecutionPlan (3 steps, linear deps)

    Orch->>Parse: Step 1 — documents in
    Note over Parse: strategy: auto<br/>PyPDF / Unstructured / OCR / Tika
    Parse-->>Orch: parsed Documents

    Orch->>Chunk: Step 2 — depends on Parse
    Note over Chunk: strategy: semantic, chunk_size: 512<br/>Fixed / Semantic / Hierarchical / Agentic
    Chunk-->>Orch: Chunks

    Orch->>Embed: Step 3 — depends on Chunk
    Note over Embed: strategy: openai<br/>OpenAI / BGE / Qwen / Nomic
    Embed-->>Orch: Chunks + embeddings

    Orch->>VS: insert / upsert (architectural; not a separate plan step yet)
    VS-->>Orch: ack

    Orch-->>API: AgentResult
    API-->>User: IngestionResponse<br/>{ingestion_id, num_documents, status, metadata}

    User->>API: GET /api/v1/ingest/{ingestion_id} (optional)
    API-->>User: status (TODO)
