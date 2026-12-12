from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.assistant import router as assistant_router
from app.api.documents import router as documents_router
from app.api.evaluation import router as evaluation_router
from app.api.graph import router as graph_router
from app.api.ingestion import router as ingestion_router
from app.api.search import router as search_router
from app.config import get_settings
from app.database.models import DocumentORM, IngestionJobORM
from app.database.session import get_db, init_db
from app.utils.logging import configure_logging, get_logger

logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    init_db()
    logger.info("Spec Intelligence backend started")
    yield
    logger.info("Spec Intelligence backend shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Multimodal Engineering Specification Intelligence System",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(documents_router)
    app.include_router(ingestion_router)
    app.include_router(search_router)
    app.include_router(graph_router)
    app.include_router(assistant_router)
    app.include_router(evaluation_router)

    @app.get("/api/health", tags=["system"])
    def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
        doc_count = db.scalar(select(func.count()).select_from(DocumentORM)) or 0
        total_pages = db.scalar(select(func.coalesce(func.sum(DocumentORM.page_count), 0))) or 0
        total_elements = db.scalar(select(func.coalesce(func.sum(DocumentORM.element_count), 0))) or 0
        total_tables = db.scalar(select(func.coalesce(func.sum(DocumentORM.table_count), 0))) or 0
        total_figures = db.scalar(select(func.coalesce(func.sum(DocumentORM.figure_count), 0))) or 0
        total_chunks = db.scalar(select(func.coalesce(func.sum(DocumentORM.chunk_count), 0))) or 0
        last_job = db.scalar(
            select(IngestionJobORM).order_by(IngestionJobORM.started_at.desc()).limit(1)
        )

        return {
            "status": "ok",
            "app_name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
            "llm_provider": settings.llm_provider,
            "vector_backend": settings.vector_backend,
            "graph_backend": settings.graph_backend,
            "vision_retrieval_enabled": settings.enable_vision_retrieval,
            "stats": {
                "documents": doc_count,
                "pages_processed": total_pages,
                "elements_extracted": total_elements,
                "tables_extracted": total_tables,
                "figures_extracted": total_figures,
                "chunks_indexed": total_chunks,
                "last_ingestion_status": last_job.status if last_job else "none",
            },
        }

    return app


app = create_app()
