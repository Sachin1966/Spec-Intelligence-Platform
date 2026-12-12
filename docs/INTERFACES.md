# Component Interfaces & Data Contracts

All contracts are enforced in `backend/app/schemas/` using Pydantic v2.

## 1. Document Element Schema (`elements.jsonl`)
- **Producer:** WS1 (`app/ingestion/pipeline.py`)
- **Consumers:** WS2 (`chunker.py`), WS3 (`extractor.py`), WS4 (`get_section`, `CitationVerifier`)
- **Fields:** `element_id`, `doc_id`, `document_revision`, `element_type`, `section_number`, `section_title`, `page`, `bbox` (`x0, y0, x1, y1`), `text`, `extraction_method`, `confidence`, `parent_element_id`, `image_path`, `metadata`.

## 2. Chunk Schema (`chunks.jsonl`)
- **Producer:** WS2 (`app/retrieval/chunker.py`)
- **Consumers:** `FAISSVectorStore`, `BM25Index`, `HybridRetriever`
- **Fields:** `chunk_id`, `doc_id`, `document_revision`, `section_number`, `section_title`, `section_hierarchy`, `page`, `end_page`, `element_type`, `element_ids`, `parent_chunk_id`, `child_chunk_ids`, `bbox`, `text`, `token_count`.

## 3. Knowledge Graph Schema & Query API
- **Producer:** WS3 (`app/knowledge_graph/`)
- **Consumers:** WS4 (`graph_query`, `resolve_entity`), Frontend KG Explorer
- **Provenance on every Node & Edge:** `doc_id`, `revision`, `section`, `page`, `element_id`, `extraction_method` (`rule | llm | vlm`), `confidence`.

## 4. Agent Tool Signatures (`app/agent/tools.py`)
- `search_text(query, k=8, doc_ids=None, revisions=None)`
- `search_pages(query, k=5)`
- `graph_query(entity_name=None, node_type=None, relation_type=None, target_entity=None, max_hops=2)`
- `get_section(doc_id, section_number)`
- `get_table(table_id, doc_id=None)`
- `get_figure(figure_id, doc_id=None)`
- `resolve_entity(name)`

## 5. Citation & Trace Format
- **Citation Tag:** `[Document ID | Revision | Section X | Page Y | Region]`
- **Trace:** `AgentTrace` (`trace_id`, `question`, `category`, `plan`, `tool_calls`, `reflections`, `claim_verifications`, `citations`, `declined`, `decline_reason`, `tokens_used`, `duration_ms`).

## 6. Structured Log Format (`app/utils/logging.py`)
JSON lines containing `timestamp`, `level`, `logger`, `message`, `trace_id`, and operation metrics (`duration_ms`, `peak_memory_mb`, `doc_id`).
