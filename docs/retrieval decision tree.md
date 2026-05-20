flowchart TD

START([Query Received]) --> QT{Query Type?}

QT -->|factoid / lookup| FACT[Factoid branch]
QT -->|conversational| CONV[Conversational branch]
QT -->|analytical / multi-hop| MHOP[Multi-hop branch]
QT -->|enterprise search| ENT[Enterprise branch]
QT -->|structured / numerical| STRUCT[Structured branch]
QT -->|summarization| SUM[Summarization branch]
QT -->|code / doc retrieval| CODE[Code-doc branch]

FACT --> BK_FACT["base_k = 5–10"]
CONV --> BK_CONV["base_k = 10–15"]
MHOP --> BK_MHOP["base_k = 30–50"]
ENT --> BK_ENT["base_k = 20–40"]
STRUCT --> BK_STRUCT["base_k = 5–10"]
SUM --> BK_SUM["base_k = 20–50"]
CODE --> BK_CODE["base_k = 10–20"]

BK_FACT --> CX
BK_CONV --> CX
BK_MHOP --> CX
BK_ENT --> CX
BK_STRUCT --> CX
BK_SUM --> CX
BK_CODE --> CX

subgraph COMPLEXITY["Complexity modifiers"]
    direction TD

    CX{Ambiguity detected?}
    CX -->|yes| AMB["ambiguity_mod = ×1.5<br/>initial_k += 10–20<br/>exploratory mode"]
    CX -->|no| CX2{Multi-hop reasoning?}

    CX2 -->|yes| MH["mh_mod = ×2.0<br/>initial_k = 50–100"]
    CX2 -->|no| CX3{Query expansion?}

    CX3 -->|yes| QE["per-query K ÷ num_queries<br/>aggregate_k unchanged<br/>qe_mod = ×0.6 per branch"]
    CX3 -->|no| CX4["complexity_mod = ×1.0"]
end

AMB --> IK
MH --> IK
QE --> IK
CX4 --> IK

IK["initial_k = min(base_k × all_mods, max_k)<br/>max_k ceiling = 100"]

subgraph RETRIEVAL_MODE["Retrieval mode modifiers"]
    direction TD

    RM1{Hybrid retrieval enabled?}

    RM1 -->|yes| HYB["hybrid_mod = ×1.4<br/>recall-oriented K<br/>initial_k += 20–30%"]
    RM1 -->|no| RM2{Dense vs sparse?}

    RM2 -->|dense only| DENSE["dense retrieval<br/>precision-first<br/>mod = ×1.0"]
    RM2 -->|sparse only| SPARSE["sparse retrieval<br/>recall-first<br/>mod = ×1.2"]
    RM2 -->|both| HYB
end

IK --> RM1

HYB --> M1
DENSE --> M1
SPARSE --> M1

subgraph MMR_CHECK["MMR + diversity"]
    direction TD

    M1{MMR enabled?}

    M1 -->|yes| MMR_K["mmr_k = initial_k × diversity_factor<br/>diversity_factor = 1.3–1.5<br/>retrieval pool grows 30–50%"]
    M1 -->|no| MMR_PASS["K unchanged"]
end

MMR_K --> R1
MMR_PASS --> R1

subgraph RERANK_CHECK["Reranking logic"]
    direction TD

    R1{Reranker available?}

    R1 -->|yes| RK["initial_k = final_k × 5–10<br/>fetch wide, rerank narrow"]

    R1 -->|no| RK_PASS["initial_k = final candidate pool"]

    R1 -->|latency-sensitive| RK_LAT["rerank depth capped<br/>rerank_k ≤ 20<br/>skip if p99 > budget"]
end

RK --> IT1
RK_PASS --> IT1
RK_LAT --> IT1

subgraph ITER_CHECK["Iterative retrieval"]
    direction TD

    IT1{Iterative retrieval enabled?}

    IT1 -->|yes| ITER["iter_k_0 = base_k<br/>iter_k_n = iter_k_n-1 × 1.5<br/>max iterations = 3<br/>stop if confidence > threshold"]

    IT1 -->|no| ITER_PASS["single-pass retrieval"]
end

ITER --> CF1
ITER_PASS --> CF1

subgraph CONF_CHECK["Confidence + score-dropoff gating"]
    direction TD

    CF1{Retrieve scores computed?}

    CF1 -->|yes| CF2{Similarity score dropoff sharp?}
    CF1 -->|no| CF_PASS["confidence OK<br/>K unchanged"]

    CF2 -->|yes| CUTOFF["adaptive cutoff<br/>final_k = elbow_index<br/>discard low-score tail"]
    CF2 -->|no| CF3{Confidence < threshold?}

    CF3 -->|yes| RETRY["retry_k = current_k × 1.5–2.0<br/>cap at max_k<br/>re-retrieve"]
    CF3 -->|no| CF_PASS
end

CUTOFF --> TB1
RETRY --> TB1
CF_PASS --> TB1

subgraph TOKEN_GATE["Token budget gating"]
    direction TD

    TB1{Token budget constrained?}

    TB1 -->|yes| TB2{Context compression enabled?}
    TB1 -->|no| TB3{Long-context model available?}

    TB2 -->|yes| COMP["compression allows larger upstream K<br/>final_k = token_budget / compressed_chunk_tokens<br/>allow initial_k = 50–100"]

    TB2 -->|no| HARD_CAP["final_k = token_budget / avg_chunk_tokens<br/>hard cap applied<br/>typical final_k = 5–15"]

    TB3 -->|yes| LC["final_k up to 50–100<br/>minimal budget pressure"]

    TB3 -->|no| STD_BUDGET["standard budget<br/>final_k = 10–30"]
end

COMP --> LAT1
HARD_CAP --> LAT1
LC --> LAT1
STD_BUDGET --> LAT1

subgraph LATENCY_CHECK["Latency budget check"]
    direction TD

    LAT1{Latency budget tight?}

    LAT1 -->|yes| LAT_REDUCE["reduce rerank depth<br/>skip MMR diversity pass<br/>final_k = 10–20"]

    LAT1 -->|no| LAT_PASS["full retrieval budget retained"]
end

LAT_REDUCE --> FK1
LAT_PASS --> FK1

subgraph FINAL_K["Final K resolution"]
    direction TD

    FK1["rerank_k = initial_k × rerank_ratio<br/>rerank_ratio = 0.1–0.2"]

    FK1 --> FK2["final_k = min(rerank_k, token_cap_k, latency_cap_k)"]

    FK2 --> FK3{final_k < min_k?}

    FK3 -->|yes| FK4["floor final_k = 3–5<br/>prevent retrieval starvation"]

    FK3 -->|no| FK5["final_k confirmed"]
end

FK4 --> OUT
FK5 --> OUT

OUT(["initial_k → retrieval pool<br/>rerank_k → reranker<br/>final_k → final context"])

class FACT,CONV,MHOP,ENT,STRUCT,SUM,CODE branch
class BK_FACT,BK_CONV,BK_MHOP,BK_ENT,BK_STRUCT,BK_SUM,BK_CODE kval
class AMB,MH,QE,CX4 kval
class HYB,DENSE,SPARSE kval
class MMR_K,MMR_PASS kval
class RK,RK_PASS,RK_LAT gate
class ITER,ITER_PASS kval
class CUTOFF,RETRY danger
class CF_PASS kval
class COMP,HARD_CAP,LC,STD_BUDGET gate
class LAT_REDUCE,LAT_PASS formula
class FK1,FK2,FK4,FK5 formula
class START,OUT terminal
class IK formula
