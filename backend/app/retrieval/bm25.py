from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import List, Optional

from rank_bm25 import BM25Okapi

from app.retrieval.vector_store import matches_filters
from app.schemas.retrieval import ChunkRecord, SearchFilters, SearchResult


def tokenize_engineering_text(text: str) -> List[str]:
    """
    Tokenize while preserving exact engineering identifiers:
    e.g., tSenderResponse, TEST.PD.PROT.SRC.3#2, PE_SRC_Ready, vRd-1.5, 6.4.1.2
    AND adding lowercase sub-tokens for partial matching.
    """
    raw_tokens = re.findall(r"[A-Za-z0-9_.\-#]+", text)
    tokens: List[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        tokens.append(low)
        # Also split dotted/underscored/hyphenated identifiers into sub-parts
        if any(sep in low for sep in (".", "_", "-", "#")):
            for sub in re.split(r"[._\-#]+", low):
                if sub and sub != low:
                    tokens.append(sub)
    return tokens


class BM25Index:
    """Keyword-based BM25 index tailored for exact engineering identifiers."""

    def __init__(self) -> None:
        self.chunks: List[ChunkRecord] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    def add_chunks(self, chunks: List[ChunkRecord]) -> int:
        if not chunks:
            return 0
        indexable = [c for c in chunks if not c.metadata.get("is_parent_section")]
        if not indexable:
            indexable = chunks

        self.chunks.extend(indexable)
        self.corpus_tokens.extend(tokenize_engineering_text(c.text) for c in indexable)
        self.bm25 = BM25Okapi(self.corpus_tokens)
        return len(indexable)

    def search(
        self,
        query: str,
        k: int = 10,
        filters: Optional[SearchFilters] = None,
    ) -> List[SearchResult]:
        if self.bm25 is None or not self.chunks:
            return []

        q_tokens = tokenize_engineering_text(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: List[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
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
                    score=score,
                    retrieval_method="bm25",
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
        with (directory / "bm25.pkl").open("wb") as f:
            pickle.dump({"chunks": self.chunks, "corpus_tokens": self.corpus_tokens}, f)

    def load(self, directory: Path) -> bool:
        path = directory / "bm25.pkl"
        if not path.exists():
            return False
        with path.open("rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.corpus_tokens = data["corpus_tokens"]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None
        return True
