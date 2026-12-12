from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import DocumentORM
from app.database.session import get_db
from app.ingestion.pdf_loader import extract_pdfs_from_zip, orm_to_document_record, register_pdf
from app.ingestion.pipeline import read_elements_jsonl
from app.schemas.documents import DocumentListResponse, DocumentPageResponse, DocumentRecord

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload", response_model=List[DocumentRecord], status_code=status.HTTP_201_CREATED)
async def upload_documents(
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> List[DocumentRecord]:
    settings = get_settings()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    registered: List[DocumentRecord] = []

    for upload in files:
        if not upload.filename:
            continue
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in {".pdf", ".zip"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Only .pdf and .zip are allowed.")

        dest = settings.raw_dir / Path(upload.filename).name
        size = 0
        with dest.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File '{upload.filename}' exceeds {settings.max_upload_size_mb} MB limit.",
                    )
                out.write(chunk)

        if suffix == ".zip":
            pdf_paths = extract_pdfs_from_zip(dest, settings.raw_dir / dest.stem)
            for pdf_path in pdf_paths:
                rec, _ = register_pdf(db, pdf_path, settings=settings)
                registered.append(rec)
        else:
            rec, _ = register_pdf(db, dest, settings=settings)
            registered.append(rec)

    return registered


@router.get("", response_model=DocumentListResponse)
def list_documents(db: Session = Depends(get_db)) -> DocumentListResponse:
    rows = db.scalars(select(DocumentORM).order_by(DocumentORM.created_at.desc())).all()
    docs = [orm_to_document_record(r) for r in rows]
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{doc_id}", response_model=DocumentRecord)
def get_document(doc_id: str, db: Session = Depends(get_db)) -> DocumentRecord:
    orm = db.get(DocumentORM, doc_id)
    if orm is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return orm_to_document_record(orm)


@router.get("/{doc_id}/pages/{page}", response_model=DocumentPageResponse)
def get_document_page(doc_id: str, page: int, db: Session = Depends(get_db)) -> DocumentPageResponse:
    orm = db.get(DocumentORM, doc_id)
    if orm is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    if page < 1 or page > orm.page_count:
        raise HTTPException(status_code=404, detail=f"Page {page} out of range (1..{orm.page_count})")

    settings = get_settings()
    elements_path = settings.processed_dir / doc_id / "elements.jsonl"
    page_elements = [
        e.model_dump() for e in read_elements_jsonl(elements_path) if e.page == page
    ]
    img_path = settings.page_images_dir / doc_id / f"page_{page:04d}.png"
    return DocumentPageResponse(
        doc_id=doc_id,
        document_revision=orm.document_revision,
        page=page,
        image_path=str(img_path) if img_path.exists() else None,
        elements=page_elements,
    )


@router.get("/{doc_id}/pages/{page}/image")
def get_document_page_image(doc_id: str, page: int):
    settings = get_settings()
    img_path = settings.page_images_dir / doc_id / f"page_{page:04d}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Rendered page image not found for {doc_id} p.{page}")
    return FileResponse(path=str(img_path), media_type="image/png")
