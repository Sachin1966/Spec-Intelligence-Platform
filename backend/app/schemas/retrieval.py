from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.elements import BoundingBox, ElementType


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    document_revision: str
    section_number: Optional[str] = None
    section_title: Optional[str] = None
    section_hierarchy: List[str] = Field(default_factory=list)
    page: int
    end_page: Optional[int] = None
    element_type: ElementType
    element_ids: List[str] = Field(default_factory=list)
    parent_chunk_id: Optional[str] = None
    child_chunk_ids: List[str] = Field(default_factory=list)
    bbox: Optional[BoundingBox] = None
    text: str
    token_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchFilters(BaseModel):
    doc_ids: Optional[List[str]] = None
    revisions: Optional[List[str]] = None
    element_types: Optional[List[ElementType]] = None
    section_prefix: Optional[str] = None
    page_min: Optional[int] = None
    page_max: Optional[int] = None


class SearchResult(BaseModel):
    chunk_id: str
    doc_id: str
    document_revision: str
    section: Optional[str] = None
    section_title: Optional[str] = None
    page: int
    element_type: ElementType
    text: str
    score: float
    retrieval_method: str  # dense | bm25 | hybrid_rrf | reranked
    bbox: Optional[BoundingBox] = None
    element_ids: List[str] = Field(default_factory=list)
    parent_chunk_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VisualPageResult(BaseModel):
    doc_id: str
    document_revision: str
    page: int
    image_path: str
    score: float
    retrieval_method: str = "colpali_maxsim"
    region_bbox: Optional[BoundingBox] = None
    visual_summary: Optional[str] = None
    mapped_element_ids: List[str] = Field(default_factory=list)
