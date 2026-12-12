from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.react_agent import SpecIntelligenceAgent
from app.agent.tools import AgentToolset
from app.config import get_settings
from app.database.models import DocumentORM
from app.database.session import SessionLocal, init_db
from app.ingestion.pipeline import write_jsonl
from app.knowledge_graph.extractor import KnowledgeGraphExtractor
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.main import app
from app.retrieval.chunker import build_hierarchical_chunks
from app.retrieval.hybrid import HybridRetriever
from app.schemas.elements import BoundingBox, DocumentElement, ElementType, StitchedTable, StructuredFigure


def _seed_corpus_for_agent():
    init_db()
    settings = get_settings()
    now = datetime.now(timezone.utc)

    pd_elems = [
        DocumentElement(
            element_id="pd_p1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.PARAGRAPH,
            section_number="6.4.1",
            section_title="Source Response Timing",
            page=12,
            bbox=BoundingBox(x0=50, y0=100, x1=500, y1=140),
            text="The Source shall respond to a Request message within tSenderResponse (24 ms min, 30 ms max).",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="pd_t1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.TABLE,
            section_number="6.4.1",
            page=12,
            text="Table 6.8: tSenderResponse min=24 ms, max=30 ms.",
            extraction_method="pymupdf_tables",
            metadata={"table_number": "6.8"},
        ),
    ]
    cts_elems = [
        DocumentElement(
            element_id="cts_p1",
            doc_id="SYNTH_PD_CTS",
            document_revision="Q3 2026",
            element_type=ElementType.PARAGRAPH,
            section_number="4.2",
            section_title="Source Protocol Tests",
            page=5,
            bbox=BoundingBox(x0=50, y0=80, x1=500, y1=130),
            text="Compliance test TEST.PD.PROT.SRC.3 checks the Source response time to a Request message against timer tSenderResponse.",
            extraction_method="pymupdf",
        )
    ]

    write_jsonl(settings.processed_dir / "SYNTH_PD" / "elements.jsonl", pd_elems)
    write_jsonl(
        settings.processed_dir / "SYNTH_PD" / "tables.jsonl",
        [
            StitchedTable(
                table_id="tbl_6_8",
                doc_id="SYNTH_PD",
                document_revision="R3.2 V1.2",
                table_number="6.8",
                caption="Protocol Timers",
                start_page=12,
                end_page=12,
                pages=[12],
                headers=["Timer", "Min", "Max", "Unit"],
                rows=[["tSenderResponse", "24", "30", "ms"]],
                markdown="| Timer | Min | Max | Unit |\n| --- | --- | --- | --- |\n| tSenderResponse | 24 | 30 | ms |",
                extraction_method="pymupdf_tables",
            )
        ],
    )
    write_jsonl(
        settings.processed_dir / "SYNTH_PD" / "figures.jsonl",
        [
            StructuredFigure(
                figure_id="fig_8_1",
                doc_id="SYNTH_PD",
                document_revision="R3.2 V1.2",
                figure_number="8.1",
                caption="Figure 8.1 Source Policy Engine",
                page=13,
                image_path="fig_8_1.png",
                description="Source transitions from PE_SRC_Send_Capabilities to PE_SRC_Evaluate_Capability.",
            )
        ],
    )
    write_jsonl(settings.processed_dir / "SYNTH_PD_CTS" / "elements.jsonl", cts_elems)

    with SessionLocal() as db:
        for doc_id, rev, pages in [("SYNTH_PD", "R3.2 V1.2", 20), ("SYNTH_PD_CTS", "Q3 2026", 10)]:
            db.merge(
                DocumentORM(
                    doc_id=doc_id,
                    title=doc_id,
                    filename=f"{doc_id}.pdf",
                    document_revision=rev,
                    sha256=f"sha_{doc_id}",
                    page_count=pages,
                    source_path=f"{doc_id}.pdf",
                    ingestion_status="completed",
                    created_at=now,
                    updated_at=now,
                )
            )
        db.commit()

    all_elems = pd_elems + cts_elems
    retriever = HybridRetriever(use_hashing_fallback=True)
    retriever.index_chunks(build_hierarchical_chunks(all_elems))
    retriever.save(settings.indexes_dir)

    kg = NetworkXGraphStore()
    extractor = KnowledgeGraphExtractor()
    nodes, edges = extractor.extract_from_elements(all_elems)
    for n in nodes:
        kg.add_node(n)
    for e in edges:
        kg.add_edge(e)
    kg.save(settings.graph_dir)
    return retriever, kg, settings


def test_agent_tools_and_multihop_citation():
    retriever, kg, settings = _seed_corpus_for_agent()
    toolset = AgentToolset(retriever=retriever, graph_store=kg, settings=settings)

    # Test get_section, get_table, get_figure, resolve_entity
    sec = toolset.get_section("SYNTH_PD", "6.4.1")
    assert len(sec["elements"]) == 2
    tbl = toolset.get_table("tbl_6_8", doc_id="SYNTH_PD")
    assert tbl["table_number"] == "6.8"
    fig = toolset.get_figure("fig_8_1", doc_id="SYNTH_PD")
    assert fig["figure_number"] == "8.1"
    res = toolset.resolve_entity("tSenderResponse")
    assert len(res["matches"]) >= 1

    with SessionLocal() as db:
        agent = SpecIntelligenceAgent(toolset=toolset, db=db, settings=settings)
        resp = agent.answer(
            "Which compliance test checks a Source's response time to a Request message, and which timer and limit does it use?"
        )
        assert resp.declined is False
        assert "tSenderResponse" in resp.answer
        assert len(resp.citations) >= 1
        assert any(c.verified for c in resp.citations)


def test_agent_honest_decline_and_api():
    _seed_corpus_for_agent()
    with TestClient(app) as client:
        r_decl = client.post(
            "/api/assistant/ask",
            json={"question": "What does IEEE 802.11be (Wi-Fi 7) require for multi-link operation?"},
        )
        assert r_decl.status_code == 200
        body = r_decl.json()
        assert body["declined"] is True
        assert body["citations"] == []

        trace_id = body["trace_id"]
        r_tr = client.get(f"/api/assistant/trace/{trace_id}")
        assert r_tr.status_code == 200
        assert r_tr.json()["declined"] is True

        # Multi-turn chat memory & session history endpoints
        r1 = client.post(
            "/api/assistant/ask",
            json={"question": "What does tSenderResponse limit?"},
        )
        assert r1.status_code == 200
        sid = r1.json()["session_id"]
        assert sid is not None

        r2 = client.post(
            "/api/assistant/ask",
            json={"question": "Which compliance test checks it?", "session_id": sid},
        )
        assert r2.status_code == 200
        assert r2.json()["session_id"] == sid

        r_sess = client.get("/api/assistant/sessions")
        assert r_sess.status_code == 200
        assert any(s["session_id"] == sid and s["message_count"] == 4 for s in r_sess.json())

        r_hist = client.get(f"/api/assistant/sessions/{sid}")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["messages"]) == 4

        r_del = client.delete(f"/api/assistant/sessions/{sid}")
        assert r_del.status_code == 200
