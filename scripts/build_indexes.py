"""CLI script to chunk ingested elements and build FAISS, BM25, and Visual indexes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from sqlalchemy import select

from app.config import get_settings
from app.database.models import DocumentORM
from app.database.session import SessionLocal, init_db
from app.ingestion.pipeline import read_elements_jsonl
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.chunker import build_hierarchical_chunks, save_chunks_jsonl
from app.retrieval.hybrid import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chunk, FAISS, BM25, and visual indexes.")
    parser.add_argument("--hashing-fallback", action="store_true", help="Use deterministic hashing embedder")
    args = parser.parse_args()

    settings = get_settings()
    init_db()
    retriever = HybridRetriever(use_hashing_fallback=args.hashing_fallback)
    vindex = VisualPageIndex()

    with SessionLocal() as db:
        docs = db.scalars(select(DocumentORM)).all()
        for doc in docs:
            elem_path = settings.processed_dir / doc.doc_id / "elements.jsonl"
            if not elem_path.exists():
                continue
            elems = read_elements_jsonl(elem_path)
            chunks = build_hierarchical_chunks(elems)
            save_chunks_jsonl(settings.chunks_dir / doc.doc_id / "chunks.jsonl", chunks)
            indexed_count = retriever.index_chunks(chunks)
            doc.chunk_count = len(chunks)
            v_count = vindex.index_document_pages(doc.doc_id, doc.document_revision, settings.page_images_dir)
            print(f"[{doc.doc_id}] chunks={len(chunks)} (indexed={indexed_count}), visual_pages={v_count}")
        db.commit()

    retriever.save(settings.indexes_dir)
    vindex.save(settings.indexes_dir)
    print(f"Indexes saved to {settings.indexes_dir}")


if __name__ == "__main__":
    main()
