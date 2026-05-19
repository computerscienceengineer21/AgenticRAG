flowchart TB

    %% =========================
    %% USER + ORCHESTRATOR
    %% =========================
    U[User Query]

    O[Orchestrator Agent<br/>Global Workflow Controller]

    U --> O

    %% =========================
    %% KNOWLEDGE INGESTION
    %% =========================
    subgraph INGESTION["Knowledge Ingestion Pipeline"]

        direction LR

        DS[(Documents / PDFs / APIs / DBs)]

        PA[Parsing Agent]
        PT[Parsing Tools<br/>PDF Parser / OCR / HTML Extractor]

        CA[Chunking Agent]
        CT[Chunking Tools<br/>Semantic / Recursive / Token Chunking]

        EA[Embedding Agent]
        ET[Embedding Tools<br/>OpenAI / BGE / E5 Embeddings]

        VDB[(Vector DB<br/>FAISS / Pinecone / Qdrant)]

        DS --> PA

        PA --> PT
        PT --> PA

        PA --> CA

        CA --> CT
        CT --> CA

        CA --> EA

        EA --> ET
        ET --> EA

        EA --> VDB

    end

    %% =========================
    %% QUERY PIPELINE
    %% =========================
    subgraph QUERY["Agentic Query Pipeline"]

        direction TB

        QTA[Query Transform Agent]
        QTT[Transform Tools<br/>Rewrite / Multi-Query / HyDE]

        RA[Retrieval Agent]
        RT[Retrieval Tools<br/>Dense / Sparse / Hybrid Search]

        RRA[Re-ranking Agent]
        RRT[Re-ranking Tools<br/>Cross Encoder / ColBERT]

        GA[Generation Agent]
        GT[Generation Tools<br/>LLMs / Structured Output]

        EVA[Evaluation Agent]
        EVT[Evaluation Tools<br/>Faithfulness / Relevance / Groundedness]

        QTA --> QTT
        QTT --> QTA

        QTA --> RA

        RA --> RT
        RT --> RA

        RA --> RRA

        RRA --> RRT
        RRT --> RRA

        RRA --> GA

        GA --> GT
        GT --> GA

        GA --> EVA

        EVA --> EVT
        EVT --> EVA

    end

    %% =========================
    %% ORCHESTRATION FLOW
    %% =========================
    O --> QTA

    RA --> VDB
    VDB --> RA

    %% =========================
    %% SHARED INFRASTRUCTURE
    %% =========================
    subgraph OPS["Shared Infrastructure"]

        MEM[(Shared Memory / State Store)]
        LOG[(Tracing / Observability)]
        POLICY[(Policies / Guardrails)]
        CACHE[(Semantic Cache)]

    end

    O --> MEM
    O --> LOG
    O --> POLICY
    O --> CACHE

    PA --> MEM
    CA --> MEM
    EA --> MEM
    QTA --> MEM
    RA --> MEM
    RRA --> MEM
    GA --> MEM
    EVA --> MEM

    %% =========================
    %% FINAL RESPONSE
    %% =========================
    EVA --> O

    O --> RESP[Final Response]
