from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IngestionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED_DUPLICATE = "skipped_duplicate"


class DocumentRecord(BaseModel):
    doc_id: str
    title: str
    filename: str
    document_revision: str = "unknown"
    release_date: Optional[str] = None
    sha256: str
    page_count: int = 0
    file_size_bytes: int = 0
    source_path: str
    ingestion_status: IngestionStatus = IngestionStatus.PENDING
    element_count: int = 0
    table_count: int = 0
    figure_count: int = 0
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    documents: List[DocumentRecord]
    total: int


class DocumentPageResponse(BaseModel):
    doc_id: str
    document_revision: str
    page: int
    image_path: Optional[str] = None
    elements: List[Dict[str, Any]] = Field(default_factory=list)


class IngestionStartRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    parser: str = "pymupdf"
    enable_ocr: bool = False
    ocr_backend: str = "tesseract"
    render_pages: bool = True
    build_indexes: bool = True
    build_graph: bool = True
    force_reprocess: bool = False


class IngestionJobRecord(BaseModel):
    job_id: str
    status: IngestionStatus
    doc_ids: List[str] = Field(default_factory=list)
    total_pages: int = 0
    processed_pages: int = 0
    elements_extracted: int = 0
    tables_extracted: int = 0
    figures_extracted: int = 0
    chunks_created: int = 0
    errors: List[str] = Field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
