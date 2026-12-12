from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import DocumentORM, IngestionJobORM
from app.database.session import SessionLocal, get_db
from app.ingestion.pipeline import run_ingestion_job
from app.schemas.documents import IngestionJobRecord, IngestionStartRequest, IngestionStatus

router = APIRouter(prefix="/api/ingestion", tags=["ingestion"])


def _run_job_in_background(job_id: str, req: IngestionStartRequest, doc_ids: list[str]) -> None:
    with SessionLocal() as db:
        run_ingestion_job(
            db=db,
            job_id=job_id,
            doc_ids=doc_ids,
            parser_name=req.parser,
            enable_ocr=req.enable_ocr,
            ocr_backend=req.ocr_backend,
            render_pages=req.render_pages,
            force_reprocess=req.force_reprocess,
        )


@router.post("/start", response_model=IngestionJobRecord)
def start_ingestion(
    req: IngestionStartRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> IngestionJobRecord:
    if req.doc_ids:
        doc_ids = req.doc_ids
    else:
        doc_ids = [r.doc_id for r in db.scalars(select(DocumentORM)).all()]

    if not doc_ids:
        raise HTTPException(status_code=400, detail="No documents registered to ingest.")

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job_orm = IngestionJobORM(
        job_id=job_id,
        status=IngestionStatus.PENDING.value,
        doc_ids_json=json.dumps(doc_ids),
        started_at=datetime.now(timezone.utc),
    )
    db.add(job_orm)
    db.commit()

    background_tasks.add_task(_run_job_in_background, job_id, req, doc_ids)

    return IngestionJobRecord(
        job_id=job_id,
        status=IngestionStatus.PENDING,
        doc_ids=doc_ids,
        started_at=job_orm.started_at,
    )


@router.get("/{job_id}/status", response_model=IngestionJobRecord)
def get_ingestion_status(job_id: str, db: Session = Depends(get_db)) -> IngestionJobRecord:
    job_orm = db.get(IngestionJobORM, job_id)
    if job_orm is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found")
    return IngestionJobRecord(
        job_id=job_orm.job_id,
        status=IngestionStatus(job_orm.status),
        doc_ids=json.loads(job_orm.doc_ids_json or "[]"),
        total_pages=job_orm.total_pages,
        processed_pages=job_orm.processed_pages,
        elements_extracted=job_orm.elements_extracted,
        tables_extracted=job_orm.tables_extracted,
        figures_extracted=job_orm.figures_extracted,
        chunks_created=job_orm.chunks_created,
        errors=json.loads(job_orm.errors_json or "[]"),
        started_at=job_orm.started_at,
        completed_at=job_orm.completed_at,
        duration_seconds=job_orm.duration_seconds,
    )
