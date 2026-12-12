from __future__ import annotations

import zipfile
from pathlib import Path

import fitz  # PyMuPDF
from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.session import SessionLocal, init_db
from app.ingestion.pdf_loader import extract_pdfs_from_zip, register_pdf
from app.ingestion.pipeline import ingest_document, read_elements_jsonl
from app.main import app


def _create_synthetic_spec_pdf(path: Path) -> Path:
    """Create a synthetic 2-page engineering PDF with sections, multi-page table, and figure."""
    doc = fitz.open()

    # Page 1
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 30), "USB Power Delivery Specification R3.2 V1.2 Page 1 of 2", fontsize=8)
    p1.insert_text((50, 70), "6.4 Protocol Layer Timers", fontsize=14)
    p1.insert_text((50, 95), "6.4.1 Source Response Timing", fontsize=12)
    p1.insert_text(
        (50, 118),
        "The Source shall respond to a Request message within tSenderResponse.",
        fontsize=10,
    )
    p1.insert_text((50, 150), "Table 6.8 Protocol Layer Timers", fontsize=10)
    rows_p1 = [
        ["Timer", "Min", "Max", "Unit"],
        ["tSenderResponse", "24", "30", "ms"],
        ["tTypeCSinkWaitCap", "310", "620", "ms"],
    ]
    _draw_table(p1, x0=50, y0=165, col_widths=[140, 80, 80, 80], row_h=24, rows=rows_p1)

    # Page 2 (continuation of Table 6.8 + Figure)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 30), "USB Power Delivery Specification R3.2 V1.2 Page 2 of 2", fontsize=8)
    p2.insert_text((50, 65), "Table 6.8 Protocol Layer Timers (continued)", fontsize=10)
    rows_p2 = [
        ["Timer", "Min", "Max", "Unit"],
        ["tPSTransition", "450", "550", "ms"],
    ]
    _draw_table(p2, x0=50, y0=80, col_widths=[140, 80, 80, 80], row_h=24, rows=rows_p2)

    p2.draw_rect(fitz.Rect(60, 220, 300, 320))
    p2.insert_text((80, 270), "PE_SRC_Send_Capabilities -> PE_SRC_Evaluate_Capability", fontsize=9)
    p2.insert_text((60, 340), "Figure 8.1 Source Policy Engine State Diagram", fontsize=10)

    doc.set_metadata({"title": "Synthetic USB PD R3.2 V1.2 Spec"})
    doc.save(str(path))
    doc.close()
    return path


def _draw_table(page: fitz.Page, x0: float, y0: float, col_widths: list[float], row_h: float, rows: list[list[str]]) -> None:
    for r_idx, row in enumerate(rows):
        cur_x = x0
        cur_y = y0 + r_idx * row_h
        for c_idx, cell in enumerate(row):
            w = col_widths[c_idx]
            rect = fitz.Rect(cur_x, cur_y, cur_x + w, cur_y + row_h)
            page.draw_rect(rect)
            page.insert_text((cur_x + 5, cur_y + 16), cell, fontsize=9)
            cur_x += w


def test_zip_extraction_ignores_macosx(tmp_path: Path):
    pdf_src = _create_synthetic_spec_pdf(tmp_path / "USB_PD_R3.2_V1.2_synth.pdf")
    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(pdf_src, arcname="USB_PD_R3.2_V1.2_synth.pdf")
        zf.writestr("__MACOSX/._USB_PD_R3.2_V1.2_synth.pdf", b"stub")

    extracted = extract_pdfs_from_zip(zip_path, tmp_path / "out")
    assert len(extracted) == 1
    assert extracted[0].name == "USB_PD_R3.2_V1.2_synth.pdf"


def test_ingestion_pipeline_and_table_stitching(tmp_path: Path):
    init_db()
    settings = get_settings()
    pdf_path = _create_synthetic_spec_pdf(tmp_path / "Synth_USB_PD_R3.2_V1.2.pdf")

    with SessionLocal() as db:
        rec, is_dup = register_pdf(db, pdf_path, settings=settings, doc_id_override="SYNTH_USB_PD")
        assert rec.page_count == 2
        assert "R3.2" in rec.document_revision

        rec2, is_dup2 = register_pdf(db, pdf_path, settings=settings)
        assert is_dup2 is True
        assert rec2.doc_id == rec.doc_id

        stats = ingest_document(db, rec.doc_id, settings=settings, force_reprocess=True)
        assert stats["pages"] == 2
        assert stats["elements"] > 0
        assert stats["tables"] == 1
        assert stats["figures"] >= 1

        elements_path = settings.processed_dir / rec.doc_id / "elements.jsonl"
        assert elements_path.exists()
        elems = read_elements_jsonl(elements_path)
        assert any(e.section_number == "6.4.1" for e in elems)
        assert any("tPSTransition" in e.text and "tSenderResponse" in e.text for e in elems)


def test_documents_and_ingestion_api(tmp_path: Path):
    init_db()
    pdf_path = _create_synthetic_spec_pdf(tmp_path / "API_Synth_PD_R3.2_V1.2.pdf")

    with TestClient(app) as client:
        with pdf_path.open("rb") as f:
            up = client.post("/api/documents/upload", files={"files": (pdf_path.name, f, "application/pdf")})
        assert up.status_code == 201
        docs = up.json()
        assert len(docs) == 1
        doc_id = docs[0]["doc_id"]

        listed = client.get("/api/documents")
        assert listed.status_code == 200
        assert any(d["doc_id"] == doc_id for d in listed.json()["documents"])

        start = client.post("/api/ingestion/start", json={"doc_ids": [doc_id], "force_reprocess": True})
        assert start.status_code == 200
        job_id = start.json()["job_id"]

        status_resp = client.get(f"/api/ingestion/{job_id}/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] in {"pending", "running", "completed"}

        page_resp = client.get(f"/api/documents/{doc_id}/pages/1")
        assert page_resp.status_code == 200
        assert page_resp.json()["page"] == 1
