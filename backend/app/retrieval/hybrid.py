from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import BaseEmbedder, get_embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import BaseReranker, get_reranker
from app.retrieval.vector_store import FAISSVectorStore
from app.schemas.retrieval import ChunkRecord, SearchFilters, SearchResult


class HybridRetriever:
    """Unified Dense + BM25 + RRF + Reranker retrieval engine."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        reranker: Optional[BaseReranker] = None,
        use_hashing_fallback: bool = False,
    ) -> None:
        self.embedder = embedder or get_embedder("BAAI/bge-small-en-v1.5", use_hashing_fallback=use_hashing_fallback)
        self.vector_store = FAISSVectorStore(self.embedder)
        self.bm25_index = BM25Index()
        self.reranker = reranker or get_reranker(
            "lexical" if use_hashing_fallback else "BAAI/bge-reranker-base",
            use_lexical_fallback=use_hashing_fallback,
        )

    def index_chunks(self, chunks: List[ChunkRecord]) -> int:
        n1 = self.vector_store.add_chunks(chunks)
        self.bm25_index.add_chunks(chunks)
        return n1

    def search_dense(self, query: str, k: int = 10, filters: Optional[SearchFilters] = None) -> List[SearchResult]:
        return self.vector_store.search(query, k=k, filters=filters)

    def search_bm25(self, query: str, k: int = 10, filters: Optional[SearchFilters] = None) -> List[SearchResult]:
        return self.bm25_index.search(query, k=k, filters=filters)

    def search_hybrid(
        self,
        query: str,
        k: int = 10,
        filters: Optional[SearchFilters] = None,
        use_reranker: bool = True,
        candidate_k: int = 25,
    ) -> List[SearchResult]:
        dense_hits = self.vector_store.search(query, k=candidate_k, filters=filters)
        bm25_hits = self.bm25_index.search(query, k=candidate_k, filters=filters)
        fused = reciprocal_rank_fusion([dense_hits, bm25_hits], weights=[1.0, 1.2], top_k=candidate_k)
        if use_reranker and fused:
            return self.reranker.rerank(query, fused, top_k=k)
        return fused[:k]

    def save(self, directory: Path) -> None:
        self.vector_store.save(directory)
        self.bm25_index.save(directory)

    def load(self, directory: Path) -> bool:
        v_ok = self.vector_store.load(directory)
        b_ok = self.bm25_index.load(directory)
        return v_ok and b_ok
