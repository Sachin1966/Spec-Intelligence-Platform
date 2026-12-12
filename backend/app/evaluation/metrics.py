from __future__ import annotations

import math
from typing import List, Tuple

from app.retrieval.bm25 import tokenize_engineering_text
from app.schemas.agent import Citation, ClaimVerification
from app.schemas.evaluation import GoldEvidenceRef


def _evidence_matches(retrieved: Tuple[str, int], gold: GoldEvidenceRef) -> bool:
    return retrieved[0] == gold.doc_id and retrieved[1] == gold.page


def recall_at_k(
    retrieved_doc_pages: List[Tuple[str, int]],
    gold_evidence: List[GoldEvidenceRef],
    k: int = 10,
) -> float:
    if not gold_evidence:
        return 1.0
    top_k = retrieved_doc_pages[:k]
    hits = sum(1 for g in gold_evidence if any(_evidence_matches(r, g) for r in top_k))
    return hits / len(gold_evidence)


def reciprocal_rank(
    retrieved_doc_pages: List[Tuple[str, int]],
    gold_evidence: List[GoldEvidenceRef],
) -> float:
    if not gold_evidence:
        return 1.0
    for rank, r in enumerate(retrieved_doc_pages, start=1):
        if any(_evidence_matches(r, g) for g in gold_evidence):
            return 1.0 / rank
    return 0.0


def token_f1_correctness(prediction: str, expected: str) -> float:
    p_toks = set(tokenize_engineering_text(prediction))
    g_toks = set(tokenize_engineering_text(expected))
    if not g_toks:
        return 1.0 if not p_toks else 0.0
    if not p_toks:
        return 0.0
    overlap = len(p_toks & g_toks)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return round((2 * prec * rec) / (prec + rec), 4)


def faithfulness_score(claim_verifications: List[ClaimVerification]) -> float:
    if not claim_verifications:
        return 0.0
    supported = sum(1 for c in claim_verifications if c.supported)
    return supported / len(claim_verifications)


def citation_accuracy_score(citations: List[Citation]) -> float:
    if not citations:
        return 0.0
    verified = sum(1 for c in citations if c.verified)
    return verified / len(citations)


def percentile_latency(latencies_ms: List[float], percentile: float) -> float:
    if not latencies_ms:
        return 0.0
    ordered = sorted(latencies_ms)
    idx = min(len(ordered) - 1, max(0, math.ceil((percentile / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)
