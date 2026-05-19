
%% Query pipeline — execution flow
flowchart TB
    subgraph Client["User / Client"]
        U1["POST /api/v1/query"]
        U2["GET /api/v1/query/{query_id}"]
    end

    subgraph API["apps/api"]
        QR["query.py: execute_query()"]
        QObj["Query + ExecutionContext"]
        QResp["QueryResponse"]
    end

    subgraph Boot["App startup (lifespan)"]
        OBS["setup_observability() → Phoenix/OTel"]
        DI["get_injector() → agents + orchestrator"]
        INST["instrument_fastapi() + middleware"]
    end

    subgraph OrchLayer["packages/orchestration"]
        GO["GlobalOrchestrator.execute_query()"]
        PLAN["PlannerAgent.build_execution_plan()"]
        EXEC["_execute_plan() loop"]
        WC["WorkflowContext"]
        RS["RuntimeStateStore.save_state()"]
    end

    subgraph Agents["Retrieval + Generation pipeline"]
        direction TB
        A1["QueryTransformAgent<br/>parameters: multi_query"]
        A2["RetrievalAgent<br/>parameters: hybrid, top_k=10"]
        A3["ReRankingAgent<br/>parameters: cross_encoder"]
        A4["GenerationAgent<br/>parameters: citation"]
    end

    subgraph PerAgent["BaseAgent.execute() template"]
        V["validate_input()"]
        T["select_tool()"]
        I["_execute_internal() → StrategyRegistry"]
        M["emit_metrics()"]
        V --> T --> I --> M
    end

    subgraph Stores["Data layer"]
        VS[("VectorStore.search()")]
    end

    U1 --> QR
    QR --> QObj --> GO
    Boot -.-> GO
    GO --> WC
    GO --> PLAN
    PLAN --> EXEC

    EXEC --> A1
    EXEC --> A2
  A2 --> VS
    A2 --> A3
    A3 --> A4

    A1 & A2 & A3 & A4 -.-> PerAgent
    EXEC --> RS
    GO --> QResp
    QResp --> U1
    U2 -.->|"status stub"| QResp

    style A1 fill:#e8f4fc
    style A2 fill:#e8f4fc
    style A3 fill:#fff4e6
    style A4 fill:#e8fce8
