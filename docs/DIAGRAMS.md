# System Diagrams

## 1. End-to-End Architecture
```mermaid
flowchart TB
    PDF["Source PDFs / ZIPs"] --> ING["WS1: Ingestion & Layout/OCR"]
    ING --> ELEM["elements.jsonl + tables.jsonl + figures.jsonl"]
    ING --> IMG["Rendered Page PNGs"]
    ELEM --> CHUNK["WS2: Structure-Aware Chunker"]
    CHUNK --> FAISS["FAISS Dense Index"]
    CHUNK --> BM25["BM25 Keyword Index"]
    IMG --> VIS["ColQwen / MaxSim Visual Index"]
    ELEM --> KG["WS3: KG Extractor + Entity Resolution"]
    KG --> NX["NetworkX + GraphML Store"]
    FAISS --> AGENT["WS4: ReAct Agent + Reflection"]
    BM25 --> AGENT
    VIS --> AGENT
    NX --> AGENT
    AGENT --> VERIFY["Claim & Citation Verifier"]
    VERIFY -->|Supported| ANS["Cited Answer"]
    VERIFY -->|Unsupported| DEC["Honest Decline"]
```

## 2. Multi-Hop Agent Sequence
```mermaid
sequenceDiagram
    participant U as Engineer
    participant P as Planner
    participant T as AgentToolset
    participant R as Reflection
    participant V as CitationVerifier
    U->>P: Ask multi-hop question
    P->>T: search_text(query)
    T-->>R: CTS + Base Spec hits
    P->>T: resolve_entity + graph_query
    T-->>R: TestCase -> VERIFIES -> Timer -> DEFINED_IN -> Section
    R->>V: Evidence sufficient -> verify claims & citations
    V-->>U: Grounded answer with [Doc | Rev | Section | Page | Region]
```

## 3. Knowledge Graph Ontology (Core Entities)
```mermaid
erDiagram
    Document ||--o{ Section : CONTAINS
    Section ||--o{ Table : CONTAINS
    Section ||--o{ Figure : CONTAINS
    TestCase }o--o{ Timer : VERIFIES
    TestCase }o--o{ State : VERIFIES
    State ||--o{ State : TRANSITIONS_TO
    State }o--o{ Timer : STARTS_TIMER
    Timer }o--|| Section : DEFINED_IN
```
