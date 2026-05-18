%% Query pipeline — user journey (sequence)

sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI<br/>POST /api/v1/query
    participant MW as RequestTracingMiddleware<br/>(OTel + Phoenix)
    participant Orch as GlobalOrchestrator
    participant Planner as PlannerAgent
    participant DE as DecisionEngine
    participant Ctx as WorkflowContext
    participant QT as QueryTransformAgent
    participant Ret as RetrievalAgent
    participant RR as ReRankingAgent
    participant Gen as GenerationAgent
    participant VS as VectorStore<br/>(Chroma/Qdrant/FAISS/Milvus)
    participant State as RuntimeStateStore
    participant Obs as Observability<br/>(trace_pipeline / trace_agent)

    User->>API: QueryRequest {query, user_id, session_id, parameters}
    API->>MW: HTTP request (root span)
    MW->>API: Forward with trace context

    API->>API: Build Query(id, text, parameters)
    API->>API: Build ExecutionContext(user_id, session_id)

    API->>Orch: execute_query(query, context)
    Note over Orch,Obs: @trace_pipeline(name="query_pipeline")

    Orch->>Ctx: WorkflowContext(query=query)
    Orch->>Planner: build_execution_plan(query, workflow_context, context)
    Planner->>DE: select_pipeline (future / TODO)
    Planner-->>Orch: ExecutionPlan (4 steps, ASYNC)

    loop Until plan.is_complete()
        Orch->>Orch: get_ready_steps() (dependency-aware)

        par Step 1 (no deps)
            Orch->>QT: execute(AgentInput, context)
            Note over QT: strategy: multi_query<br/>HyDE / Multi-Query / Step-Back / Decomposition
            QT-->>Orch: transformed queries (AgentResult)
        and Step 2 (no deps)
            Orch->>Ret: execute(AgentInput, context)
            Note over Ret: strategy: hybrid, top_k: 10
            Ret->>VS: search (dense/sparse/hybrid/graph/colbert)
            VS-->>Ret: candidate chunks
            Ret-->>Orch: RetrievalResult
        end

        Orch->>RR: execute (depends on Retrieval)
        Note over RR: strategy: cross_encoder
        RR-->>Orch: reranked chunks

        Orch->>Gen: execute (depends on ReRanking)
        Note over Gen: strategy: citation
        Gen-->>Orch: GenerationResult (answer + citations)

        Orch->>Ctx: add_execution_step(history)
    end

    Orch->>State: save_state(execution_id, workflow + result)
    Orch-->>API: AgentResult (final step)

    API->>API: Map to QueryResponse (response, citations, metadata)
    API-->>User: 200 QueryResponse

    User->>API: GET /api/v1/query/{query_id} (optional)
    API-->>User: status (TODO: real tracking)

