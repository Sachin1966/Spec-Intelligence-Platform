from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Query

from app.config import get_settings
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.hybrid import HybridRetriever
from app.schemas.elements import ElementType
from app.schemas.retrieval import SearchFilters, SearchResult, VisualPageResult

router = APIRouter(prefix="/api/search", tags=["search"])


def _build_filters(
    doc_ids: Optional[List[str]],
    revisions: Optional[List[str]],
    element_types: Optional[List[ElementType]],
    section_prefix: Optional[str],
) -> Optional[SearchFilters]:
    if not any([doc_ids, revisions, element_types, section_prefix]):
        return None
    return SearchFilters(
        doc_ids=doc_ids,
        revisions=revisions,
        element_types=element_types,
        section_prefix=section_prefix,
    )


def _load_retriever() -> HybridRetriever:
    settings = get_settings()
    retriever = HybridRetriever(use_hashing_fallback=(settings.embedding_model == "hashing"))
    retriever.load(settings.indexes_dir)
    return retriever


@router.get("/text", response_model=List[SearchResult])
def search_text(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    mode: str = Query("bm25", pattern="^(bm25|dense)$"),
    doc_id: Optional[List[str]] = Query(None),
    revision: Optional[List[str]] = Query(None),
    element_type: Optional[List[ElementType]] = Query(None),
    section_prefix: Optional[str] = Query(None),
) -> List[SearchResult]:
    retriever = _load_retriever()
    filters = _build_filters(doc_id, revision, element_type, section_prefix)
    if mode == "dense":
        return retriever.search_dense(q, k=k, filters=filters)
    return retriever.search_bm25(q, k=k, filters=filters)


@router.get("/hybrid", response_model=List[SearchResult])
def search_hybrid(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=50),
    rerank: bool = Query(True),
    doc_id: Optional[List[str]] = Query(None),
    revision: Optional[List[str]] = Query(None),
    element_type: Optional[List[ElementType]] = Query(None),
    section_prefix: Optional[str] = Query(None),
) -> List[SearchResult]:
    retriever = _load_retriever()
    filters = _build_filters(doc_id, revision, element_type, section_prefix)
    return retriever.search_hybrid(q, k=k, filters=filters, use_reranker=rerank)


@router.get("/visual", response_model=List[VisualPageResult])
def search_visual(
    q: str = Query(..., min_length=1),
    k: int = Query(5, ge=1, le=20),
) -> List[VisualPageResult]:
    settings = get_settings()
    vindex = VisualPageIndex()
    vindex.load(settings.indexes_dir)
    return vindex.search(q, k=k, settings=settings)
