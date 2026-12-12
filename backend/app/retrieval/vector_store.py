from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from app.retrieval.embeddings import BaseEmbedder
from app.schemas.retrieval import ChunkRecord, SearchFilters, SearchResult


def matches_filters(chunk: ChunkRecord, filters: Optional[SearchFilters]) -> bool:
    if filters is None:
        return True
    if filters.doc_ids and chunk.doc_id not in filters.doc_ids:
        return False
    if filters.revisions and chunk.document_revision not in filters.revisions:
        return False
    if filters.element_types and chunk.element_type not in filters.element_types:
        return False
    if filters.section_prefix:
        if not chunk.section_number or not chunk.section_number.startswith(filters.section_prefix):
            return False
    if filters.page_min is not None and chunk.page < filters.page_min:
        return False
    if filters.page_max is not None and chunk.page > filters.page_max:
        return False
    return True


class FAISSVectorStore:
    """FAISS inner-product (cosine) vector index with metadata filtering & disk persistence."""

    def __init__(self, embedder: BaseEmbedder) -> None:
        self.embedder = embedder
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[ChunkRecord] = []

    def add_chunks(self, chunks: List[ChunkRecord]) -> int:
        if not chunks:
            return 0
        # Index child chunks (and standalone chunks), skipping giant parent-only wrappers if children exist
        indexable = [c for c in chunks if not c.metadata.get("is_parent_section")]
        if not indexable:
            indexable = chunks

        vecs = self.embedder.encode([c.text for c in indexable])
        dim = vecs.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        self.index.add(vecs)
        self.chunks.extend(indexable)
        return len(indexable)

    def search(
        self,
        query: str,
        k: int = 10,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        if self.index is None or self.index.ntotal == 0:
            return []

        q_vec = self.embedder.encode([query])
        fetch_k = min(self.index.ntotal, max(k * 4, k + 20))
        scores, indices = self.index.search(q_vec, fetch_k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chk = self.chunks[idx]
            if not matches_filters(chk, filters):
                continue
            results.append(
                SearchResult(
                    chunk_id=chk.chunk_id,
                    doc_id=chk.doc_id,
                    document_revision=chk.document_revision,
                    section=chk.section_number,
                    section_title=chk.section_title,
                    page=chk.page,
                    element_type=chk.element_type,
                    text=chk.text,
                    score=float(score),
                    retrieval_method="dense",
                    bbox=chk.bbox,
                    element_ids=chk.element_ids,
                    parent_chunk_id=chk.parent_chunk_id,
                    metadata=chk.metadata,
                )
            )
            if len(results) >= k:
                break
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(directory / "dense.faiss"))
        with (directory / "dense_chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.model_dump_json() + "\n")

    def load(self, directory: Path) -> bool:
        idx_path = directory / "dense.faiss"
        meta_path = directory / "dense_chunks.jsonl"
        if not idx_path.exists() or not meta_path.exists():
            return False
        self.index = faiss.read_index(str(idx_path))
        self.chunks = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(ChunkRecord.model_validate_json(line))
        return True
