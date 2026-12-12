from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.session import init_db
from app.main import app
from app.multimodal.colpali import LightweightPatchEmbedder, maxsim_score
from app.multimodal.visual_retrieval import VisualPageIndex
from app.retrieval.chunker import build_hierarchical_chunks, load_chunks_jsonl, save_chunks_jsonl
from app.retrieval.hybrid import HybridRetriever
from app.schemas.elements import BoundingBox, DocumentElement, ElementType
from app.schemas.retrieval import SearchFilters


def _sample_elements() -> list[DocumentElement]:
    return [
        DocumentElement(
            element_id="e_hdr",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.HEADER,
            page=1,
            text="Page 1 of 2",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="e_h1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.HEADING,
            section_number="6.4.1",
            section_title="Source Response Timing",
            page=1,
            text="6.4.1 Source Response Timing",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="e_p1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.PARAGRAPH,
            section_number="6.4.1",
            section_title="Source Response Timing",
            page=1,
            bbox=BoundingBox(x0=50, y0=100, x1=500, y1=140),
            text="When a Sink sends Request, the Source enters PE_SRC_Evaluate_Capability and starts tSenderResponse.",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="e_tbl1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.TABLE,
            section_number="6.4.1",
            section_title="Source Response Timing",
            page=1,
            text="Table 6.8\n| Timer | Min | Max | Unit |\n| --- | --- | --- | --- |\n| tSenderResponse | 24 | 30 | ms |",
            extraction_method="pymupdf_tables",
        ),
        DocumentElement(
            element_id="e_cts1",
            doc_id="SYNTH_PD_CTS",
            document_revision="Q3 2026",
            element_type=ElementType.PARAGRAPH,
            section_number="4.2",
            section_title="Protocol Tests",
            page=12,
            text="TEST.PD.PROT.SRC.3 [TEST.PD.PROT.SRC.3#2] verifies tSenderResponse limit after Request.",
            extraction_method="pymupdf",
        ),
    ]


def test_structure_aware_chunking(tmp_path: Path):
    chunks = build_hierarchical_chunks(_sample_elements())
    # Header filtered out; parent section chunks + child chunks created
    assert all(c.element_type != ElementType.HEADER for c in chunks)
    parents = [c for c in chunks if c.metadata.get("is_parent_section")]
    children = [c for c in chunks if not c.metadata.get("is_parent_section")]
    assert len(parents) == 2
    assert len(children) == 3
    assert all(c.parent_chunk_id is not None for c in children)

    out_path = tmp_path / "chunks.jsonl"
    save_chunks_jsonl(out_path, chunks)
    loaded = load_chunks_jsonl(out_path)
    assert len(loaded) == len(chunks)


def test_hybrid_retrieval_and_persistence(tmp_path: Path):
    chunks = build_hierarchical_chunks(_sample_elements())
    retriever = HybridRetriever(use_hashing_fallback=True)
    added = retriever.index_chunks(chunks)
    assert added == 3

    # Exact identifier BM25 search
    bm25_hits = retriever.search_bm25("TEST.PD.PROT.SRC.3#2", k=3)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0].doc_id == "SYNTH_PD_CTS"

    # Hybrid search with metadata filter
    hyb_hits = retriever.search_hybrid(
        "tSenderResponse Request limit",
        k=5,
        filters=SearchFilters(doc_ids=["SYNTH_PD"]),
    )
    assert len(hyb_hits) >= 1
    assert all(h.doc_id == "SYNTH_PD" for h in hyb_hits)

    # Save and reload
    retriever.save(tmp_path / "idx")
    reloaded = HybridRetriever(use_hashing_fallback=True)
    assert reloaded.load(tmp_path / "idx") is True
    assert len(reloaded.search_hybrid("tSenderResponse", k=2)) >= 1


def test_visual_maxsim_and_search_api(tmp_path: Path):
    init_db()
    settings = get_settings()

    # Build and save indexes in settings.indexes_dir so API routes can serve them
    chunks = build_hierarchical_chunks(_sample_elements())
    retriever = HybridRetriever(use_hashing_fallback=True)
    retriever.index_chunks(chunks)
    retriever.save(settings.indexes_dir)

    # Test MaxSim operator directly
    embedder = LightweightPatchEmbedder()
    q_vecs = embedder.embed_query("tSenderResponse table")
    assert maxsim_score(q_vecs, q_vecs) > 0.0

    vindex = VisualPageIndex(embedder=embedder)
    vindex.save(settings.indexes_dir)

    with TestClient(app) as client:
        r1 = client.get("/api/search/text", params={"q": "tSenderResponse", "mode": "bm25", "k": 3})
        assert r1.status_code == 200
        assert len(r1.json()) >= 1

        r2 = client.get("/api/search/hybrid", params={"q": "Source Request tSenderResponse", "k": 3})
        assert r2.status_code == 200
        assert len(r2.json()) >= 1

        r3 = client.get("/api/search/visual", params={"q": "state diagram", "k": 2})
        assert r3.status_code == 200
