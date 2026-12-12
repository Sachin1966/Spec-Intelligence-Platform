from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.retrieval.bm25 import tokenize_engineering_text
from app.schemas.retrieval import SearchResult
from app.utils.logging import get_logger

logger = get_logger("retrieval.reranker")


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: List[SearchResult], top_k: int = 10) -> List[SearchResult]:
        ...


class LexicalOverlapReranker(BaseReranker):
    """Fast deterministic reranker prioritizing exact engineering identifiers over generic stop words."""

    _STOP = {
        "what", "does", "which", "where", "when", "how", "the", "and", "for", "with",
        "from", "that", "this", "are", "is", "in", "to", "of", "a", "an", "test", "checks",
    }

    def rerank(self, query: str, candidates: List[SearchResult], top_k: int = 10) -> List[SearchResult]:
        if not candidates:
            return []
        q_tokens = [t for t in tokenize_engineering_text(query) if t not in self._STOP]
        if not q_tokens:
            q_tokens = tokenize_engineering_text(query)
        q_weights = {
            t: (3.0 if any(c in t for c in (".", "_", "-")) or len(t) >= 10 else 1.0)
            for t in set(q_tokens)
        }
        total_w = sum(q_weights.values()) or 1.0

        scored: List[SearchResult] = []
        for cand in candidates:
            c_tokens = set(tokenize_engineering_text(cand.text))
            matched_w = sum(w for t, w in q_weights.items() if t in c_tokens)
            overlap = matched_w / total_w
            combined = 0.4 * cand.score + 0.6 * overlap
            scored.append(
                cand.model_copy(
                    update={"score": round(combined, 6), "retrieval_method": "reranked"}
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker using sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading CrossEncoder model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, candidates: List[SearchResult], top_k: int = 10) -> List[SearchResult]:
        if not candidates:
            return []
        self._load()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)
        reranked = [
            cand.model_copy(update={"score": float(s), "retrieval_method": "reranked"})
            for cand, s in zip(candidates, scores)
        ]
        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]


def get_reranker(model_name: str, use_lexical_fallback: bool = False) -> BaseReranker:
    if use_lexical_fallback or model_name == "lexical":
        return LexicalOverlapReranker()
    return CrossEncoderReranker(model_name=model_name)
