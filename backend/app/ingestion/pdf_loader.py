from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DocumentORM
from app.schemas.documents import DocumentRecord, IngestionStatus
from app.utils.logging import get_logger, log_event

logger = get_logger("ingestion.pdf_loader")

_REVISION_PATTERNS = [
    re.compile(r"(R\d+\.\d+[\s_]+V\d+\.\d+)", re.IGNORECASE),
    re.compile(r"(Rev(?:ision)?[\s_]*[\d\.]+|Revision[\s_]*Q\d[\s_]*\d{4})", re.IGNORECASE),
    re.compile(r"(Release[\s_]*[\d\.]+)", re.IGNORECASE),
    re.compile(r"(v\d+\.\d+(?:\.\d+)?)", re.IGNORECASE),
]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def infer_doc_id(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")
    return cleaned[:48] or "DOC"


def infer_revision(filename: str, first_page_text: str = "") -> str:
    for source in (filename, first_page_text[:1500]):
        for pat in _REVISION_PATTERNS:
            m = pat.search(source)
            if m:
                return re.sub(r"_+", " ", m.group(1)).strip()
    return "unknown"


def inspect_pdf(file_path: Path) -> Dict[str, object]:
    """Extract PDF metadata, page count, revision, and SHA-256 without loading all pages."""
    sha256 = compute_sha256(file_path)
    size_bytes = file_path.stat().st_size
    with fitz.open(file_path) as doc:
        page_count = doc.page_count
        meta = doc.metadata or {}
        first_page_text = doc[0].get_text("text") if page_count > 0 else ""
    title = (meta.get("title") or "").strip() or Path(file_path).stem
    revision = infer_revision(file_path.name, first_page_text)
    return {
        "title": title,
        "page_count": page_count,
        "sha256": sha256,
        "file_size_bytes": size_bytes,
        "document_revision": revision,
        "pdf_metadata": meta,
    }


def extract_pdfs_from_zip(zip_path: Path, dest_dir: Path) -> List[Path]:
    """Safely extract valid PDFs from a ZIP, ignoring __MACOSX/ and ._* stub files."""
    extracted: List[Path] = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            base = Path(name).name
            if "__MACOSX" in name or base.startswith("._") or not base.lower().endswith(".pdf"):
                continue
            target = dest_dir / base
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def register_pdf(
    db: Session,
    file_path: Path,
    settings: Optional[Settings] = None,
    doc_id_override: Optional[str] = None,
) -> Tuple[DocumentRecord, bool]:
    """
    Register a PDF in SQLite with SHA-256 deduplication.
    Returns (DocumentRecord, is_duplicate).
    """
    settings = settings or get_settings()
    info = inspect_pdf(file_path)
    sha256 = str(info["sha256"])

    existing = db.scalar(select(DocumentORM).where(DocumentORM.sha256 == sha256))
    if existing is not None:
        log_event(
            logger,
            20,
            "Duplicate PDF detected via SHA-256",
            doc_id=existing.doc_id,
            filename=file_path.name,
            sha256=sha256,
        )
        return orm_to_document_record(existing), True

    doc_id = doc_id_override or infer_doc_id(file_path.name)
    # Ensure unique doc_id if another revision has the same base name
    suffix = 1
    candidate = doc_id
    while db.get(DocumentORM, candidate) is not None:
        suffix += 1
        candidate = f"{doc_id[:42]}_{suffix}"
    doc_id = candidate

    now = datetime.now(timezone.utc)
    orm = DocumentORM(
        doc_id=doc_id,
        title=str(info["title"]),
        filename=file_path.name,
        document_revision=str(info["document_revision"]),
        sha256=sha256,
        page_count=int(info["page_count"]),
        file_size_bytes=int(info["file_size_bytes"]),
        source_path=str(file_path.resolve()),
        ingestion_status=IngestionStatus.PENDING.value,
        metadata_json=json.dumps(info["pdf_metadata"], default=str),
        created_at=now,
        updated_at=now,
    )
    db.add(orm)
    db.commit()
    db.refresh(orm)
    log_event(
        logger,
        20,
        "Registered PDF document",
        doc_id=doc_id,
        revision=orm.document_revision,
        pages=orm.page_count,
        sha256=sha256,
    )
    return orm_to_document_record(orm), False


def orm_to_document_record(orm: DocumentORM) -> DocumentRecord:
    return DocumentRecord(
        doc_id=orm.doc_id,
        title=orm.title,
        filename=orm.filename,
        document_revision=orm.document_revision,
        release_date=orm.release_date,
        sha256=orm.sha256,
        page_count=orm.page_count,
        file_size_bytes=orm.file_size_bytes,
        source_path=orm.source_path,
        ingestion_status=IngestionStatus(orm.ingestion_status),
        element_count=orm.element_count,
        table_count=orm.table_count,
        figure_count=orm.figure_count,
        chunk_count=orm.chunk_count,
        created_at=orm.created_at,
        updated_at=orm.updated_at,
        metadata=json.loads(orm.metadata_json or "{}"),
    )
