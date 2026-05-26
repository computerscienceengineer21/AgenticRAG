%% Document ingestion - user journey (single orchestrator path)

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
    Planner->>Planner: document classification + policy routing
    Planner->>Planner: parser chain + chunker chain + fallbacks
    Planner-->>Orch: ExecutionPlan + decision metadata

    Orch->>Parse: Step 1 — documents in
    Note over Parse: strategy assigned by planner<br/>(executor only; no self-routing)
    Parse-->>Orch: parsed Documents

    Orch->>Chunk: Step 2 — depends on Parse
    Note over Chunk: strategy assigned by planner<br/>(executor only; no self-routing)
    Chunk-->>Orch: Chunks

    Orch->>Embed: Step 3 — depends on Chunk
    Note over Embed: strategy assigned by planner
    Embed-->>Orch: Chunks + embeddings

    Orch->>VS: insert / upsert (architectural; not a separate plan step yet)
    VS-->>Orch: ack

    Orch-->>API: AgentResult
    API-->>User: IngestionResponse<br/>{ingestion_id, num_documents, status, metadata}

    User->>API: GET /api/v1/ingest/{ingestion_id} (optional)
    API-->>User: status (TODO)
