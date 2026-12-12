from __future__ import annotations

from typing import Dict, List, Optional

from app.schemas.retrieval import SearchResult


def reciprocal_rank_fusion(
    ranked_lists: List[List[SearchResult]],
    weights: Optional[List[float]] = None,
    rrf_k: int = 60,
    top_k: int = 10,
) -> List[SearchResult]:
    """
    Combine multiple ranked SearchResult lists via Reciprocal Rank Fusion (RRF):
    score(d) = sum_i weight_i / (rrf_k + rank_i(d))
    """
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    fused_scores: Dict[str, float] = {}
    best_item: Dict[str, SearchResult] = {}

    for weight, results in zip(weights, ranked_lists):
        for rank, item in enumerate(results, start=1):
            cid = item.chunk_id
            fused_scores[cid] = fused_scores.get(cid, 0.0) + weight / (rrf_k + rank)
            if cid not in best_item:
                best_item[cid] = item

    sorted_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)
    out: List[SearchResult] = []
    for cid in sorted_ids[:top_k]:
        orig = best_item[cid]
        out.append(
            orig.model_copy(
                update={
                    "score": round(fused_scores[cid], 6),
                    "retrieval_method": "hybrid_rrf",
                }
            )
        )
    return out
