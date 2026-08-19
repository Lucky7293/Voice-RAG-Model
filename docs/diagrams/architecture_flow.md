# Architecture And Flow Diagrams

## End-To-End Pipeline

```mermaid
flowchart LR
    A["User voice"] --> B["Sarvam saaras STT (translate + detect lang)"]
    B --> C["Transcript + language"]
    C --> D["Input guardrail"]
    C --> E["Query embedding (e5-small ONNX)"]
    D --> F{"Allowed?"}
    F -- "No" --> R["Deterministic refusal"]
    F -- "Yes" --> RT["Language route (per-lang index)"]
    E --> RT
    RT --> CA{"Semantic cache hit?"}
    CA -- "Yes" --> M["Answer"]
    CA -- "No" --> OT{"Off-topic centroid gate"}
    OT -- "Refuse" --> R
    OT -- "Pass" --> G["FAISS HNSW retrieval (per-lang)"]
    G --> H["Parent-merge context"]
    H --> CF{"Confidence gate (top score)"}
    CF -- "Low" --> R
    CF -- "OK" --> BUD{"Budget remaining?"}
    BUD -- ">= min" --> S["SLM synthesize (mT5-small INT8 ONNX)"]
    BUD -- "< min" --> X["Extractive fallback"]
    S --> K["Output grounding check"]
    X --> K
    K --> L{"Grounded?"}
    L -- "Yes" --> M
    L -- "No" --> N["Safe fallback"]
    M --> CP["Populate cache"]
```

## Async Execution Shape

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI Harness
    participant STT as Sarvam saaras
    participant GR as Guardrails
    participant EMB as e5 ONNX Embedder
    participant VDB as FAISS HNSW (per-lang)
    participant SLM as mT5 ONNX / Extractive

    UI->>API: audio (wav)
    API->>STT: transcribe+translate
    STT-->>API: transcript + language_code
    par fast checks
        API->>GR: input policy
        API->>EMB: embed "query: ..." 
    end
    API->>API: route language, check cache + centroid gate
    API->>VDB: top-k query (inner product)
    VDB-->>API: child hits
    API->>API: merge parent context, confidence gate
    alt budget remains
        API->>SLM: grounded input, greedy decode
    else budget tight
        API->>SLM: extractive fallback
    end
    SLM-->>API: answer
    API->>GR: output grounding check
    API-->>UI: answer or refusal + per-stage telemetry
```

## Parent-Child Retrieval

```mermaid
flowchart TB
    P["Parent passage"] --> C1["Child chunk 1"]
    P --> C2["Child chunk 2"]
    P --> C3["Child chunk 3"]
    C1 --> E1["Embedding"]
    C2 --> E2["Embedding"]
    C3 --> E3["Embedding"]
    E1 --> V["Vector index"]
    E2 --> V
    E3 --> V
    V --> H1["Hit: child 2"]
    V --> H2["Hit: child 3"]
    H1 --> M["Merge by parent_id"]
    H2 --> M
    M --> CTX["Full parent context"]
```

## Latency Budget

```mermaid
gantt
    title Target Critical Path Under 200 ms (cold, generation included)
    dateFormat X
    axisFormat %L ms
    section Voice
    Sarvam STT (network)   :0, 45
    section Parallel Checks
    Input guardrail        :45, 8
    Query embed (e5 ONNX)  :45, 20
    section Route + Gates
    Language route + cache :65, 5
    Off-topic centroid     :70, 3
    section Retrieval
    FAISS HNSW search      :73, 8
    Parent merge + gate    :81, 6
    section Generation
    SLM decode (INT8, <=32 tok) :87, 95
    Grounding check        :182, 8
    section Fallback (budget tight)
    Extractive answer      :87, 6
```

## Test Gates

```mermaid
flowchart LR
    A["Unit tests"] --> B["Integration tests"]
    B --> C["Latency benchmark"]
    C --> D["Live smoke test"]
    D --> E["Submission QA"]
```

