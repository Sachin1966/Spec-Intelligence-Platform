from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.config import get_settings
from app.database.models import DocumentORM
from app.database.session import SessionLocal, init_db
from app.evaluation.ablation import run_ablation
from app.evaluation.dataset import build_synthetic_eval_dataset
from app.evaluation.metrics import percentile_latency, recall_at_k, reciprocal_rank, token_f1_correctness
from app.ingestion.pipeline import write_jsonl
from app.knowledge_graph.extractor import KnowledgeGraphExtractor
from app.knowledge_graph.graph_store import NetworkXGraphStore
from app.main import app
from app.retrieval.chunker import build_hierarchical_chunks
from app.retrieval.hybrid import HybridRetriever
from app.schemas.elements import BoundingBox, DocumentElement, ElementType
from app.schemas.evaluation import AblationConfig, GoldEvidenceRef


def _seed_eval_corpus():
    init_db()
    settings = get_settings()
    now = datetime.now(timezone.utc)
    elems = [
        DocumentElement(
            element_id="ev_pd_p1",
            doc_id="SYNTH_PD",
            document_revision="R3.2 V1.2",
            element_type=ElementType.PARAGRAPH,
            section_number="6.4.1",
            page=12,
            bbox=BoundingBox(x0=50, y0=100, x1=500, y1=140),
            text="The Source shall respond to a Request message within tSenderResponse (24 ms min, 30 ms max).",
            extraction_method="pymupdf",
        ),
        DocumentElement(
            element_id="ev_cts_p1",
            doc_id="SYNTH_PD_CTS",
            document_revision="Q3 2026",
            element_type=ElementType.PARAGRAPH,
            section_number="4.2",
            page=5,
            bbox=BoundingBox(x0=50, y0=80, x1=500, y1=130),
            text="Compliance test TEST.PD.PROT.SRC.3 checks the Source response time to a Request message against timer tSenderResponse.",
            extraction_method="pymupdf",
        ),
    ]
    write_jsonl(settings.processed_dir / "SYNTH_PD" / "elements.jsonl", [elems[0]])
    write_jsonl(settings.processed_dir / "SYNTH_PD_CTS" / "elements.jsonl", [elems[1]])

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

    retriever = HybridRetriever(use_hashing_fallback=True)
    retriever.index_chunks(build_hierarchical_chunks(elems))
    retriever.save(settings.indexes_dir)

    kg = NetworkXGraphStore()
    nodes, edges = KnowledgeGraphExtractor().extract_from_elements(elems)
    for n in nodes:
        kg.add_node(n)
    for e in edges:
        kg.add_edge(e)
    kg.save(settings.graph_dir)
    return retriever, kg, settings


def test_eval_metrics_math():
    gold = [GoldEvidenceRef(doc_id="USB_PD", page=120)]
    assert recall_at_k([("USB_PD", 120), ("OTHER", 1)], gold, k=10) == 1.0
    assert reciprocal_rank([("OTHER", 1), ("USB_PD", 120)], gold) == 0.5
    assert token_f1_correctness("tSenderResponse 24 ms", "tSenderResponse 24 ms") == 1.0
    assert percentile_latency([10.0, 20.0, 30.0, 40.0], 50) == 20.0


def test_ablation_suite_a_through_f_and_api():
    retriever, kg, settings = _seed_eval_corpus()
    questions = build_synthetic_eval_dataset()

    with SessionLocal() as db:
        for cfg in AblationConfig:
            res = run_ablation(
                config=cfg,
                questions=questions,
                dataset_name="synthetic_fixture",
                db=db,
                retriever=retriever,
                graph_store=kg,
                settings=settings,
            )
            assert res.executed is True
            assert res.question_count == len(questions)
            if cfg == AblationConfig.F:
                assert res.metrics.recall_at_10 >= 0.8
                assert res.metrics.refusal_accuracy == 1.0
                assert res.metrics.citation_accuracy >= 0.8

    with TestClient(app) as client:
        r_run = client.post("/api/evaluation/run", params={"config": "F", "use_synthetic": True})
        assert r_run.status_code == 200
        assert r_run.json()["config"] == "F"

        r_list = client.get("/api/evaluation/metrics")
        assert r_list.status_code == 200
        assert len(r_list.json()) >= 6
