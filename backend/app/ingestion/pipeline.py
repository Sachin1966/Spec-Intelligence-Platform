from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.models import DocumentORM, IngestionJobORM
from app.ingestion.figures import extract_and_structure_figures
from app.ingestion.ocr import get_ocr_adapter
from app.ingestion.parser import get_parser_adapter
from app.ingestion.tables import extract_raw_tables, stitch_tables
from app.multimodal.image_renderer import render_pdf_pages
from app.multimodal.vlm import BaseVLMAdapter, get_vlm_adapter
from app.schemas.documents import IngestionJobRecord, IngestionStatus
from app.schemas.elements import DocumentElement
from app.utils.logging import get_logger, log_event, track_execution

logger = get_logger("ingestion.pipeline")


def write_jsonl(path: Path, records: List[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            if hasattr(rec, "model_dump_json"):
                f.write(rec.model_dump_json() + "\n")
            else:
                f.write(json.dumps(rec, default=str) + "\n")


def read_elements_jsonl(path: Path) -> List[DocumentElement]:
    if not path.exists():
        return []
    items: List[DocumentElement] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(DocumentElement.model_validate_json(line))
    return items


def ingest_document(
    db: Session,
    doc_id: str,
    settings: Optional[Settings] = None,
    parser_name: str = "pymupdf",
    enable_ocr: bool = False,
    ocr_backend: str = "tesseract",
    render_pages: bool = True,
    force_reprocess: bool = False,
    vlm: Optional[BaseVLMAdapter] = None,
) -> Dict[str, int]:
    """Run WS1 multimodal document ingestion for a single registered PDF."""
    settings = settings or get_settings()
    orm = db.get(DocumentORM, doc_id)
    if orm is None:
        raise KeyError(f"Document '{doc_id}' not found")

    if orm.ingestion_status == IngestionStatus.COMPLETED.value and not force_reprocess:
        log_event(logger, 20, "Skipping already-ingested document", doc_id=doc_id)
        return {
            "pages": orm.page_count,
            "elements": orm.element_count,
            "tables": orm.table_count,
            "figures": orm.figure_count,
        }

    pdf_path = Path(orm.source_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Source PDF missing at {pdf_path}")

    orm.ingestion_status = IngestionStatus.RUNNING.value
    db.commit()

    with track_execution(logger, "ingest_document", doc_id=doc_id, revision=orm.document_revision):
        # 1. Optional page rendering (needed for OCR and visual retrieval)
        rendered_pages: Dict[int, Path] = {}
        if render_pages or enable_ocr:
            rendered_pages = render_pdf_pages(
                pdf_path=pdf_path,
                output_dir=settings.page_images_dir,
                doc_id=doc_id,
                dpi=settings.render_dpi,
            )

        # 2. Layout-aware parsing
        parser = get_parser_adapter(parser_name)
        text_elements = parser.parse_pages(pdf_path, doc_id=doc_id, revision=orm.document_revision)

        # 3. Optional OCR fallback/augmentation for sparse/scanned pages
        ocr_elements: List[DocumentElement] = []
        if enable_ocr and rendered_pages:
            ocr_adapter = get_ocr_adapter(ocr_backend, tesseract_cmd=settings.tesseract_cmd)
            if ocr_adapter.is_available():
                pages_with_text = {e.page for e in text_elements if len(e.text.strip()) > 20}
                for p_num, img_path in rendered_pages.items():
                    if p_num not in pages_with_text:
                        ocr_elements.extend(
                            ocr_adapter.run_single_page(
                                image_path=img_path,
                                doc_id=doc_id,
                                revision=orm.document_revision,
                                page=p_num,
                            )
                        )
            else:
                logger.warning("OCR requested (%s) but backend is not available", ocr_backend)

        # 4. Table extraction & multi-page stitching
        raw_tables = extract_raw_tables(pdf_path, doc_id=doc_id, revision=orm.document_revision)
        stitched_tables, table_elements = stitch_tables(raw_tables, doc_id=doc_id, revision=orm.document_revision)

        # 5. Figure cropping & VLM structuring
        figures_dir = settings.processed_dir / "figures"
        vlm_adapter = vlm or get_vlm_adapter(settings)
        structured_figures, figure_elements = extract_and_structure_figures(
            pdf_path=pdf_path,
            figures_dir=figures_dir,
            doc_id=doc_id,
            revision=orm.document_revision,
            vlm=vlm_adapter,
            dpi=settings.render_dpi,
        )

        all_elements = text_elements + ocr_elements + table_elements + figure_elements
        all_elements.sort(key=lambda e: (e.page, e.bbox.y0 if e.bbox else 0.0))

        # 6. Export JSONL artifacts
        out_dir = settings.processed_dir / doc_id
        write_jsonl(out_dir / "elements.jsonl", all_elements)
        write_jsonl(out_dir / "tables.jsonl", stitched_tables)
        write_jsonl(out_dir / "figures.jsonl", structured_figures)

        # 7. Update SQLite record
        orm.ingestion_status = IngestionStatus.COMPLETED.value
        orm.element_count = len(all_elements)
        orm.table_count = len(stitched_tables)
        orm.figure_count = len(structured_figures)
        orm.updated_at = datetime.now(timezone.utc)
        db.commit()

    return {
        "pages": orm.page_count,
        "elements": len(all_elements),
        "tables": len(stitched_tables),
        "figures": len(structured_figures),
    }


def run_ingestion_job(
    db: Session,
    job_id: str,
    doc_ids: List[str],
    parser_name: str = "pymupdf",
    enable_ocr: bool = False,
    ocr_backend: str = "tesseract",
    render_pages: bool = True,
    force_reprocess: bool = False,
) -> IngestionJobRecord:
    """Execute an ingestion job across one or more documents and persist status."""
    settings = get_settings()
    job_orm = db.get(IngestionJobORM, job_id)
    if job_orm is None:
        raise KeyError(f"Job '{job_id}' not found")

    t0 = time.perf_counter()
    job_orm.status = IngestionStatus.RUNNING.value
    job_orm.started_at = datetime.now(timezone.utc)
    db.commit()

    errors: List[str] = []
    total_pages = 0
    processed_pages = 0
    total_elements = 0
    total_tables = 0
    total_figures = 0

    for doc_id in doc_ids:
        orm = db.get(DocumentORM, doc_id)
        if orm:
            total_pages += orm.page_count
        try:
            res = ingest_document(
                db=db,
                doc_id=doc_id,
                settings=settings,
                parser_name=parser_name,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
                render_pages=render_pages,
                force_reprocess=force_reprocess,
            )
            processed_pages += res["pages"]
            total_elements += res["elements"]
            total_tables += res["tables"]
            total_figures += res["figures"]
        except Exception as exc:
            logger.exception("Ingestion failed for %s", doc_id)
            errors.append(f"{doc_id}: {exc}")
            if orm:
                orm.ingestion_status = IngestionStatus.FAILED.value
                db.commit()

    duration = round(time.perf_counter() - t0, 3)
    chunks_created = 0
    if total_elements > 0:
        chunks_created = _rebuild_indexes_and_graph(db, settings)

    job_orm.total_pages = total_pages
    job_orm.processed_pages = processed_pages
    job_orm.elements_extracted = total_elements
    job_orm.tables_extracted = total_tables
    job_orm.figures_extracted = total_figures
    job_orm.chunks_created = chunks_created
    job_orm.errors_json = json.dumps(errors)
    job_orm.completed_at = datetime.now(timezone.utc)
    job_orm.duration_seconds = duration
    job_orm.status = IngestionStatus.FAILED.value if errors and total_elements == 0 else IngestionStatus.COMPLETED.value
    db.commit()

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
        errors=errors,
        started_at=job_orm.started_at,
        completed_at=job_orm.completed_at,
        duration_seconds=job_orm.duration_seconds,
    )


def _rebuild_indexes_and_graph(db: Session, settings: Settings) -> int:
    """Rebuild FAISS, BM25, visual indexes, and Knowledge Graph after ingestion and clear API caches."""
    from sqlalchemy import select

    from app.knowledge_graph.extractor import KnowledgeGraphExtractor
    from app.knowledge_graph.graph_store import NetworkXGraphStore
    from app.multimodal.visual_retrieval import VisualPageIndex
    from app.retrieval.chunker import build_hierarchical_chunks, save_chunks_jsonl
    from app.retrieval.hybrid import HybridRetriever
    from app.schemas.elements import StructuredFigure

    retriever = HybridRetriever(use_hashing_fallback=(settings.embedding_model == "hashing"))
    vindex = VisualPageIndex()
    extractor = KnowledgeGraphExtractor()
    kg = NetworkXGraphStore()
    total_chunks = 0

    docs = db.scalars(select(DocumentORM)).all()
    for doc in docs:
        elem_path = settings.processed_dir / doc.doc_id / "elements.jsonl"
        if not elem_path.exists():
            continue
        elems = read_elements_jsonl(elem_path)
        chunks = build_hierarchical_chunks(elems)
        save_chunks_jsonl(settings.chunks_dir / doc.doc_id / "chunks.jsonl", chunks)
        retriever.index_chunks(chunks)
        doc.chunk_count = len(chunks)
        total_chunks += len(chunks)
        vindex.index_document_pages(doc.doc_id, doc.document_revision, settings.page_images_dir)

        fig_path = settings.processed_dir / doc.doc_id / "figures.jsonl"
        figs: List[StructuredFigure] = []
        if fig_path.exists():
            figs = [StructuredFigure.model_validate_json(ln) for ln in fig_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        nodes, edges = extractor.extract_from_elements(elems, figs)
        for n in nodes:
            kg.add_node(n)
        for e in edges:
            kg.add_edge(e)

    db.commit()
    retriever.save(settings.indexes_dir)
    vindex.save(settings.indexes_dir)
    kg.flag_stale_references()
    kg.save(settings.graph_dir)

    # Invalidate in-memory API caches so new data is immediately queryable
    try:
        from app.api.assistant import _load_cached_deps
        from app.api.graph import _load_store

        _load_cached_deps.cache_clear()
        _load_store.cache_clear()
    except Exception:
        pass

    return total_chunks
