# Evaluation & Ablation Framework

## Ablation Configurations (A–F)
- **A:** Naive dense RAG (`FAISSVectorStore`).
- **B:** Dense + BM25 + RRF + Reranker (`HybridRetriever`).
- **C:** Vision retrieval only (`VisualPageIndex` MaxSim).
- **D:** Hybrid (B) + Vision (C) + structured tables/figures.
- **E:** D + Knowledge Graph (`graph_query`).
- **F:** E + Agent Planning + Reflection + Claim & Citation Verification.

## Metrics Implemented (`app/evaluation/metrics.py`)
- `recall_at_10`, `mrr`
- `answer_correctness` (token F1 / rubric)
- `faithfulness` (supported claims / total claims)
- `citation_accuracy` (verified citations / total citations)
- `refusal_accuracy` (correct declines on out-of-corpus queries)
- `p50_latency_ms`, `p95_latency_ms`, `avg_tokens_per_query`, `peak_memory_mb`

## Corpus Status Note
Automated CI tests (`tests/test_phase7_evaluation.py`) execute Configurations A–F against `build_synthetic_eval_dataset()` (`is_synthetic=True`). Real-corpus evaluation requires ingesting the 7 licensed specification PDFs into `DATA_DIR` and running `scripts/evaluate.py --dataset data/evaluation/gold.jsonl`.
