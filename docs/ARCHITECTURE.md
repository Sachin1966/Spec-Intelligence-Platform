# System Architecture

## Overview
Spec Intelligence separates **Document Ingestion (WS1)**, **Multimodal Indexing (WS2)**, **Knowledge Graph Construction (WS3)**, **Agentic Reasoning & Verification (WS4)**, and **Evaluation (WS5)** behind typed Pydantic contracts and FastAPI REST/SSE endpoints.

## Components
| Module | Responsibility | Inputs | Outputs |
|---|---|---|---|
| `app/ingestion/` | PDF/ZIP loading, SHA-256 dedup, layout parsing, OCR, table stitching, figure cropping | Raw PDFs / ZIPs | `elements.jsonl`, `tables.jsonl`, `figures.jsonl` |
| `app/multimodal/` | Page PNG rendering, VLM figure structuring, ColQwen/MaxSim visual index | PDFs, cropped figures | `page_*.png`, `visual_pages.pkl` |
| `app/retrieval/` | Structure-aware chunking, embeddings, FAISS, BM25, RRF fusion, reranking | `elements.jsonl` | `chunks.jsonl`, `dense.faiss`, `bm25.pkl` |
| `app/knowledge_graph/` | Ontology validation, Pass 1/2 extraction, entity resolution, NetworkX store | `elements.jsonl`, `figures.jsonl` | `knowledge_graph.json`, `knowledge_graph.graphml` |
| `app/agent/` & `app/verification/` | Query planning, 7 typed tools, ReAct + reflection loop, claim & citation verification | User question, indexes, KG | `AssistantResponse`, `AgentTrace` (SQLite) |
| `app/evaluation/` | Gold/synthetic dataset loader, metrics, Ablation Runner A–F | `GoldQuestion` list | `AblationRunResult` (SQLite + JSON) |

## Model & Adapter Choices
- **Local-First & Graceful Fallbacks:** `LLM_PROVIDER` defaults to `mock` (`GroundedSynthesizerLLM`) for deterministic offline verification and supports `ollama` (`qwen2.5:7b-instruct` / `qwen2.5vl:7b`) or `openai`-compatible endpoints.
- **Embeddings & Reranking:** `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5`) + `CrossEncoderReranker` (`BAAI/bge-reranker-base`), with `HashingEmbedder` and `LexicalOverlapReranker` fallbacks for CPU-light/offline environments.
- **Storage:** SQLite (`spec_intelligence.db`) + disk-persisted FAISS/BM25/NetworkX artifacts under `DATA_DIR` (`D:\spec-intelligence-data`).

## Known Limitations
- `DoclingParserAdapter`, `MarkerParserAdapter`, `UnlimitedOCRAdapter`, and `ColQwenAdapter` require their respective optional packages and CUDA GPU hardware; on CPU-only or 4 GB VRAM systems, the pipeline uses `PyMuPDFParserAdapter`, `LightweightPatchEmbedder`, and `MockVLMAdapter`/`OllamaVLMAdapter`.
