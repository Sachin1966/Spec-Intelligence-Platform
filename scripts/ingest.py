"""CLI script to register and ingest PDFs/ZIPs from a directory."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings
from app.database.session import SessionLocal, init_db
from app.ingestion.pdf_loader import extract_pdfs_from_zip, register_pdf
from app.ingestion.pipeline import ingest_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest specification PDFs into Spec Intelligence.")
    parser.add_argument("source", type=Path, help="PDF file, ZIP archive, or directory of PDFs/ZIPs.")
    parser.add_argument("--parser", default="pymupdf", help="Layout parser adapter (pymupdf | docling | marker)")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR fallback for sparse/scanned pages")
    parser.add_argument("--force", action="store_true", help="Force re-processing of already ingested docs")
    args = parser.parse_args()

    settings = get_settings()
    init_db()

    pdfs: list[Path] = []
    if args.source.is_dir():
        for p in sorted(args.source.iterdir()):
            if p.suffix.lower() == ".pdf":
                pdfs.append(p)
            elif p.suffix.lower() == ".zip":
                pdfs.extend(extract_pdfs_from_zip(p, settings.raw_dir / p.stem))
    elif args.source.suffix.lower() == ".zip":
        pdfs.extend(extract_pdfs_from_zip(args.source, settings.raw_dir / args.source.stem))
    elif args.source.suffix.lower() == ".pdf":
        pdfs.append(args.source)
    else:
        raise SystemExit(f"Unsupported input: {args.source}")

    with SessionLocal() as db:
        for pdf in pdfs:
            rec, is_dup = register_pdf(db, pdf, settings=settings)
            status_tag = "duplicate" if is_dup else "registered"
            print(f"[{status_tag}] {rec.doc_id} ({rec.page_count} pages, rev={rec.document_revision})")
            stats = ingest_document(
                db=db,
                doc_id=rec.doc_id,
                settings=settings,
                parser_name=args.parser,
                enable_ocr=args.ocr,
                force_reprocess=args.force,
            )
            print(f"  -> elements={stats['elements']}, tables={stats['tables']}, figures={stats['figures']}")


if __name__ == "__main__":
    main()
