# Spec Intelligence — Multimodal Engineering Specification Intelligence System

**Live App:** https://spec-intelligence-platform.netlify.app

An evidence-grounded, multimodal Document AI, Knowledge Graph, and Agentic RAG platform for complex engineering specifications (USB Power Delivery, USB PD CTS, USB Type-C, Type-C Functional Test, Shared Capacity Charger CTS, USB4, and Tech 2).

## Key Capabilities
- **WS1 — Document Intelligence & OCR:** SHA-256 deduplicated PDF/ZIP ingestion (ignoring `__MACOSX/` & `._*`), layout-aware parsing (`PyMuPDF`, optional `Docling`/`Marker` adapters), OpenCV + Tesseract & experimental `Unlimited-OCR` adapters, multi-page table stitching (`StitchedTable`), and figure cropping + VLM structuring (`StructuredFigure`).
- **WS2 — Multimodal Retrieval:** Structure-aware parent-child chunking (`Section → Subsection → Atomic Table/Figure`), dense vector search (`FAISS`), engineering-identifier `BM25`, Reciprocal Rank Fusion (`RRF`), cross-encoder reranking, and modular MaxSim visual page retrieval (`ColQwen2.5` / lightweight patch fallback).
- **WS3 — Knowledge Graph:** 18-node / 14-relation ontology validated via Pydantic, two-pass extraction (deterministic regex/tables + structured figures), entity resolution with merge logs, stale cross-reference flagging, and `NetworkX` JSON/GraphML persistence.
- **WS4 — Agentic RAG & Verification:** Query planner, 7 typed tools (`search_text`, `search_pages`, `graph_query`, `get_section`, `get_table`, `get_figure`, `resolve_entity`), ReAct + reflection loop, claim-level citation verifier (`[Doc | Rev | Section | Page | Region]`), and honest declines for out-of-corpus questions.
- **WS5 — Evaluation & Ablations:** Reproducible metrics (`Recall@10`, `MRR`, `token F1 correctness`, `faithfulness`, `citation_accuracy`, `refusal_accuracy`, `p50/p95` latency) across Configurations `A`–`F`.

## Quickstart (Local)

### 1. Environment Configuration
Copy `.env.example` to `.env`. For fast I/O and large corpora on Windows, point `DATA_DIR` and `DATABASE_URL` to Volume D:
```ini
DATA_DIR=D:/spec-intelligence-data
DATABASE_URL=sqlite:///D:/spec-intelligence-data/spec_intelligence.db
```

### 2. Run Backend API
```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs` · Health: `GET /api/health`

### 3. Run Frontend Console
**Deployed Frontend (Netlify):** https://spec-intelligence-platform.netlify.app
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 4. Why the Backend Runs Locally (Live Demo Architecture)
The React frontend is deployed on **Netlify**, while the Python FastAPI backend is intentionally run locally during live demos rather than on a free cloud tier:
- **Licensed Corpus Privacy:** The 6 USB-IF specifications (`2,206` pages) are licensed documents and must not be committed to public repositories or uploaded to shared free cloud storage.
- **Local Compute & Memory:** The full pipeline runs **Ollama (`llama3.2:latest`)** locally alongside **55,397** FAISS/BM25 chunks, **2,206** rendered page images, and a **90.5 MB** NetworkX Knowledge Graph (`4,532` nodes, `93,930` edges), which exceed 512 MB free-tier cloud container limits.
- **Live Demo Setup:** During live interviews/demos, the local backend (`uvicorn app.main:app --port 8000`) is connected via Cloudflare Tunnel or presented directly on `http://localhost:5173`.

### 4. CLI Pipeline
```powershell
python scripts/ingest.py D:\path\to\specs
python scripts/build_indexes.py --hashing-fallback
python scripts/build_graph.py
python scripts/specqa.py ask "Which compliance test checks tSenderResponse?" --trace
python scripts/evaluate.py --configs A,B,C,D,E,F
```

### 5. Run Test Suite
```powershell
cd backend
pytest -v
```
