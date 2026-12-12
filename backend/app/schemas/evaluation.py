from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AblationConfig(str, Enum):
    A = "A"  # Naive dense RAG
    B = "B"  # Dense + BM25 + Reranking
    C = "C"  # Vision retrieval only
    D = "D"  # Hybrid + Vision + Structured tables/figures
    E = "E"  # D + Knowledge Graph
    F = "F"  # E + Agent planning + reflection + citation verification


class GoldEvidenceRef(BaseModel):
    doc_id: str
    page: int
    element_id: Optional[str] = None
    section: Optional[str] = None


class GoldQuestion(BaseModel):
    question_id: str
    question: str
    category: str
    content_type: str = "prose"
    author: str
    expected_answer: str
    gold_evidence: List[GoldEvidenceRef] = Field(default_factory=list)
    verifier: str
    expected_refusal: bool = False
    is_synthetic: bool = False


class EvalMetrics(BaseModel):
    recall_at_10: float = 0.0
    mrr: float = 0.0
    answer_correctness: float = 0.0
    faithfulness: float = 0.0
    citation_accuracy: float = 0.0
    refusal_accuracy: float = 0.0
    table_cell_accuracy: Optional[float] = None
    figure_extraction_accuracy: Optional[float] = None
    kg_triple_precision: Optional[float] = None
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_tokens_per_query: float = 0.0
    peak_memory_mb: float = 0.0


class AblationRunResult(BaseModel):
    run_id: str
    config: AblationConfig
    dataset_name: str
    question_count: int
    executed: bool = True
    metrics: EvalMetrics
    per_category: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    notes: str = ""
